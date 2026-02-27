
import copy
from numpy import dtype
import torch
import torch.nn as nn
import torch.nn.functional as F
from zmq import device
from .layer import tdLayer, LIFLayer, LIFCell
from .activation import *

class MultiScaleProcessor(nn.Module):
    def __init__(self, K=3, kernel_size=3):
        super().__init__()
        self.K = K  # 时空连续性阈值，设为3（FSN处理最后3个时间分段）
        self.kernel_size = kernel_size
        
        # FSN：3x3卷积处理时空特征
        self.fsn_conv = nn.Conv2d(1, 1, kernel_size, padding=kernel_size//2, bias=False)
        
        self._init_fsn_weights()
    
    def _init_fsn_weights(self):
        """
        初始化FSN权重为固定值0.15
        """
        with torch.no_grad():
            self.fsn_conv.weight.fill_(0.15)
        
        # 冻结FSN权重，确保训练过程中不被更新
        self.fsn_conv.weight.requires_grad = False
    
    def spatial_feature(self,events):
        """
        第一个通道：空间尺度特征
        累积所有Tm个时间分段的所有极性事件
        """
        spatial_feature = events.sum(dim=(0, 2), keepdim=False)  # (B, H, W)
        
        # 确保添加通道维度
        if spatial_feature.dim() == 3:  # (B, H, W)
            spatial_feature = spatial_feature.unsqueeze(1)  # (B, 1, H, W)
        
        # CREST风格归一化：
        B, C, H, W = spatial_feature.shape
        
        # 计算每个样本的最大值
        max_vals = spatial_feature.view(B, C, -1).max(dim=-1, keepdim=True)[0].view(B, C, 1, 1)
        
        # CREST归一化：放大1500倍 -> 截断到255 -> 标准化到[0,1]
        spatial_feature = torch.where(max_vals > 0, 
                                     spatial_feature / max_vals * 1500.0, 
                                     spatial_feature)  # 先归一化再放大1500倍
        spatial_feature = torch.clamp(spatial_feature, max=255.0)  # 截断到255
        spatial_feature = spatial_feature / 255.0  # 最终归一化到[0,1]
        
        return spatial_feature  # (B, 1, H, W)
    
    
    def spatiotemporal_continuity(self, events):
        """
        第三个通道：时空连续性检测 - FSN机制
        """
        Tm, B, C, H, W = events.shape
        device = events.device
        dtype = events.dtype
        # 把 C=2 合成 1 通道
        if C == 1:
            x = events  # [Tm,B,1,H,W]
        else: 
            # 正负极性加和，累比原方法
            x = events.sum(dim=2, keepdim=True)

        # 取最后3个 slice（对应 BIN_2, BIN_1, BIN_0 的顺序）
        # BIN_2(最老) -> BIN_1 -> BIN_0(最新)
        if Tm >= 3:
            x3 = x[-3:]  # [3,B,1,H,W]  这里 x3[0]最老, x3[2]最新
        else:
        # 不足3片就左侧补0，保证逻辑稳定
            pad = torch.zeros((3 - Tm, B, 1, H, W), device=device, dtype=dtype)
            x3 = torch.cat([pad, x], dim=0)  # [3,B,1,H,W]

        #  K=3, alpha=2, T0/H0 计算
        K = 3
        alpha = 2.0
        # 原式: alpha * 2^(-K) * [2^(K-i) for i=1..K]
        levels = torch.tensor([2 ** (K - i) for i in range(1, K + 1)], device=device, dtype=dtype)  # [3]
         # 计算阈值 T0 和 H0
        T0 = alpha * (2.0 ** (-K)) * levels  # [3]
        H0 = T0.clone() 

        # 三步积分+发放，累计 spikes 
        mem = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
        spikes = torch.zeros((B, 1, H, W), device=device, dtype=dtype)
        
        for step in range(3):
            c0 = self.fsn_conv(x3[step])  # [B,1,H,W]
            mem = mem + c0
            mem = torch.where(mem > T0[step], mem - H0[step], mem)
            spike = torch.zeros_like(mem)
            spike = torch.where(mem > T0[step], torch.ones_like(mem), spike)
            spikes = spikes + spike
            
        BIN2 = (spikes >= (self.K - 1)).to(dtype)
        
        return BIN2  # (B, 1, H, W)
    
    
    def forward(self, events):
        """
        输入事件张量 shape: (Tm, B, C, H, W)
        输出多尺度处理后特征 shape: (B, 3, H, W)
        """
        # 采用与 AdaptiveRSNNEmbedding 相同的输入处理逻辑，并显式判定时间 / batch 位置
        if events.dim() < 4:
            raise ValueError("events 维度过小，期望至少为 4 维")

        if events.dim() == 4:  # (B,C,H,W) → 先补一个时间维
            events = events.unsqueeze(0)  # (1,B,C,H,W)
            print("Warning: 出现重大错误")
            
        if events.dim() > 5:
            # 高维输入处理：B*T*T'*C*H*W → flatten → transpose 到 (T', B*T, C, H, W)
            events = events.flatten(end_dim=-5)
            events = events.transpose(0, 1)
        elif events.dim() == 5:
                events = events.transpose(0, 1)  # (B,T,C,H,W) → (T,B,C,H,W)
        else:
            # 其他情况不应出现
            raise ValueError(f"无法解析的 events 形状: {events.shape}")
        
         # 计算空间尺度特征
        spatial_feature = self.spatial_feature(events)  # (B, 1, H, W)
        
        # 计算时空连续性特征
        st_feature = self.spatiotemporal_continuity(events)  # (B, 1, H, W)
        
        # 拼接为2通道特征
        multiscale_features = torch.cat([spatial_feature, st_feature], dim=1)  # (B, 2, H, W)
        
        
        return multiscale_features # (B, 2, H, W)
    
# 原始代码内容
class SpikeCountEmbedding(nn.Module):
    def __init__(self, nb_steps):
        super(SpikeCountEmbedding, self).__init__()
        self.nb_steps = nb_steps

    def forward(self, events):
        if events.dim() < 5:  # handle with the input for prameter registering
            events, _ = torch.broadcast_tensors(events, torch.zeros((self.nb_steps,) + events.shape))
            # events = events.unsqueeze(0)
        elif events.dim() > 5:  # handle with the input for prameter registering
            shape = events.shape[:-4]
            events = events.flatten(end_dim=-5)
            events = events.transpose(0, 1)  # get the shape of T'*(B*T)*C*H*W
        else:
            events = events.transpose(0, 1)
        return events.sum(axis=0)  # todo: recovery back to the shape of B*T*C*H*W


# B*T*T'*
class LIFEmbedding(nn.Module):
    def __init__(self, kernel_size, in_channel=2, out_channel=2, readout='sum', depth=1, **kwargs_spikes):
        super(LIFEmbedding, self).__init__()
        self.nb_steps = kwargs_spikes['nb_steps'] if 'Tm' not in kwargs_spikes else kwargs_spikes['Tm']
        kwargs_spikes['nb_steps'] = self.nb_steps
        self.readout = readout
        self.embedding_conv = tdLayer(self.build_conv(in_channel, out_channel, kernel_size, depth=depth),
                                      nb_steps=self.nb_steps)
        self.cell = LIFCell(**kwargs_spikes, return_noreset_v=True)
        self._init_weight()

    def _init_weight(self):
        for m in self.embedding_conv.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))

    def build_conv(self, in_channel, out_channel, kernel_size, depth=1):
        convs = [nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2)]
        for _ in range(depth - 1):
            convs.append(nn.ReLU(inplace=True))
            convs.append(nn.Conv2d(out_channel, out_channel, kernel_size, padding=kernel_size // 2))
        return nn.Sequential(*convs)

    def forward(self, events):
        if events.dim() < 5:  # handle with the input for prameter registering
            events, _ = torch.broadcast_tensors(events, torch.zeros((self.nb_steps,) + events.shape))
        elif events.dim() > 5:  # handle with the input for prameter registering
            shape = events.shape[:-4]
            events = events.flatten(end_dim=-5)
            events = events.transpose(0, 1)
        else:
            events = events.transpose(0, 1)
        indices = torch.arange(events.size(0) - 1, -1, -1).to(events.device)
        events = torch.index_select(events, 0, indices)
        # events = events.squeeze()
        # events = events.transpose(0, 1)
        events = self.embedding_conv(events)
        vmem = 0
        vmem_sum = 0
        spikes = []
        # 修复索引越界：使用实际events的时间维度而不是self.nb_steps  
        actual_nb_steps = min(self.nb_steps, events.size(0))
        for step in range(actual_nb_steps):  # todo: the most heavy step
            vmem, vmem_noreset, spike = self.cell(vmem, events[step])
            vmem_sum += vmem_noreset
        if self.readout == 'sum':
            return vmem_sum
        elif self.readout == 'last':
            return vmem
        else:
            raise NotImplementedError


class AdaptiveRSNNEmbedding(nn.Module):
    def __init__(self, kernel_size, in_channel=2, out_channel=2, Ts=1, split=False, spike_attach=False,
                 write_zero=False, abs=False, depth=1,
                 readout='sum',
                 **kwargs_spikes):
        super(AdaptiveRSNNEmbedding, self).__init__()
        self.kernel_size = kernel_size
        self.out_channel = out_channel  # 保存out_channel用于初始化
        self.kwargs_spikes = kwargs_spikes
        self.Ts = Ts
        self.abs = abs
        self.split = split
        self.readout = readout
        # self.record = record
        self.write_zero = write_zero
        self.nb_steps = kwargs_spikes['nb_steps'] if 'Tm' not in kwargs_spikes else kwargs_spikes['Tm']
        self.thresh = kwargs_spikes['thresh']
        self.vreset = copy.deepcopy(kwargs_spikes['vreset'])
        self.act_fun = copy.deepcopy(self.warp_spike_fn(self.kwargs_spikes['spike_fn']))
        self.depth = int(depth)
        self.gate_conv = self.build_conv(out_channel, out_channel * 2, kernel_size, depth=self.depth)
        self.input_conv = self.build_conv(in_channel, out_channel * 2, kernel_size, depth=self.depth)
        if self.split:
            self.gate_conv_agg = nn.Conv2d(out_channel, out_channel * 2, kernel_size, padding=kernel_size // 2)
            self.input_conv_agg = nn.Conv2d(in_channel, out_channel * 2, kernel_size, padding=kernel_size // 2)
        self.spike_attach = spike_attach
        self._init_weight()

    def build_conv(self, in_channel, out_channel, kernel_size, depth=1):
        convs = [nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2)]
        for _ in range(depth - 1):
            convs.append(nn.ReLU(inplace=True))
            convs.append(nn.Conv2d(out_channel, out_channel, kernel_size, padding=kernel_size // 2))
        return nn.Sequential(*convs)

    def warp_spike_fn(self, spike_fn):
        if isinstance(spike_fn, nn.Module):
            return copy.deepcopy(spike_fn)
        elif issubclass(spike_fn, torch.autograd.Function):
            return spike_fn.apply
        elif issubclass(spike_fn, torch.nn.Module):
            return spike_fn()

    def _init_weight(self):
        for m in self.input_conv.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
        for m in self.gate_conv.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='sigmoid')
        if self.split:
            nn.init.kaiming_uniform_(self.input_conv_agg.weight, nonlinearity='sigmoid')
            nn.init.orthogonal_(self.gate_conv_agg.weight, gain=nn.init.calculate_gain('relu'))

    def update(self, vmem, gate, current):
        vmem = gate * vmem + current
        spike = self.act_fun(vmem - self.thresh)
        if self.vreset is None:
            vmem_update = vmem - self.thresh * spike
        else:
            vmem_update = vmem * (1 - spike) + self.vreset * spike
        return vmem_update, vmem, spike
    # vmem, vmem_no_reset, spike_last = self.update(vmem, gate, current)

    def forward(self, events, record=False, v_record=False):
        # print("start embedding")
        shape = None
        if events.dim() < 5:  # handle with the input for prameter registering
            events, _ = torch.broadcast_tensors(events, torch.zeros((self.Ts,) + events.shape))
            return events
        elif events.dim() > 5:  # handle with the input for prameter registering
            # B*T*T'*C*H*W,
            shape = events.shape[:-4]
            events = events.flatten(end_dim=-5)
            events = events.transpose(0, 1)  # get the shape of T'*(B*T)*C*H*W
        else:  # BTCHW
            events = events.transpose(0, 1)  # get TBCHW
        # todo: revert the sequence of the input [need for test]
        indices = torch.arange(events.size(0) - 1, -1, -1).to(events.device)
        events = torch.index_select(events, 0, indices)
        # input = self.input_conv(events)
        # gs_in, cs_in = input.chunk(2, dim=-3)
        # 初始化spike_last和vmem，必须使用out_channel维度（这是SNN的输出通道数）
        B, C, H, W = events[0].shape
        spike_last = torch.zeros(B, self.out_channel, H, W, device=events.device, dtype=events.dtype)
        vmem = torch.zeros_like(spike_last)
        # if self.split:
        #     spike_last_agg = torch.zeros_like(events[0])
        #     vmem_agg = torch.zeros_like(events[0])
        # 修复aggregation维度：应该使用out_channel而不是input channel
        aggregation = torch.zeros([self.Ts, B, self.out_channel, H, W], device=events.device, dtype=events.dtype)
        # 修复维度一致性：seg_ind和t_last也需要使用out_channel维度
        seg_ind = torch.zeros(B, self.out_channel, H, W, device=events.device, dtype=torch.long)
        # 内存初始化：vmem_avg用于记录膜电位累积，使用out_channel维度
        vmem_avg = torch.zeros_like(spike_last)  # memory for the output of the embedding, 使用out_channel维度
        t_last = torch.zeros(B, self.out_channel, H, W, device=events.device, dtype=torch.long) - 1
        t_record = []
        v_record_list = []
        # 修复索引越界：使用实际events的时间维度而不是self.nb_steps
        actual_nb_steps = min(self.nb_steps, events.size(0))
        for t in range(actual_nb_steps):
            
            state = self.gate_conv(spike_last)
            g_rec, c_rec = state.chunk(2, dim=-3)
            
            #  [B, out_channel, H, W]
            inpt = self.input_conv(events[t])
            g_in, c_in = inpt.chunk(2, dim=-3)
            
            # gate是门控，由当前输入和上一时刻脉冲输出决定
            gate = torch.sigmoid(g_in + g_rec)
            # current代表的是当前时刻膜电流，由当前输入和上一时刻脉冲输出决定
            current = (c_in + c_rec)
            # todo: should call hard reset to clear the history
            # spike_last 是上一时刻的脉冲输出
            # gate_conv 是一个卷积层，将通道数扩展为原来的2倍
            # 输出 state 包含两部分信息（门控信号和当前信息量）
            # chunk(2, dim=-3) 表示在通道维度上将张量分成两份
            # g_rec: 用于门控的递归信息
            # c_rec: 用于更新的递归信息
            # events[t] 是当前时刻的输入
            # 同样通过卷积和分割得到两部分：
            # g_in: 输入的门控信号
            # c_in: 输入的更新信息
            # gate: 通过 sigmoid 函数将门控信号压缩到 (0,1) 范围
            # 结合了输入门控 g_in 和递归门控 g_rec
            # current: 将输入信息和递归信息相加
            # 用于后续的神经元更新
            
            # 都是当前时刻
            # vmem指经过了重置更新后的膜电位，
            # vmem_no_reset指未经过重置更新的膜电位，指的是只经过了乘gate+current的膜电位
            # spike_last当前时刻脉冲输出
            vmem, vmem_no_reset, spike_last = self.update(vmem, gate, current)
            # 膜电位累积是未经过脉冲发放重置的膜电位
            vmem_avg += vmem_no_reset
            v_record_list.append(vmem_no_reset[(1 - spike_last).bool()])
                # v_record_list记录未发放脉冲神经元的膜电位
                # (1 - spike_last).bool() 创建一个布尔掩码，标记未发放脉冲的位置
            spike_pos = spike_last.nonzero() 
            #nonzero()返回所有非零元素的索引 输出维度是(N, 4)的张量
            # 每一行表示一个非零元素的索引，包含四个值，分别对应四个维度
            # 例如，假设 spike_last 是一个形状为 (B, C, H, W) 的张量
            # 其中 B 是批次大小，C 是通道数，H 和 W 分别是高度和宽度
            # 则 spike_last.nonzero() 可能返回如下索引：
            # tensor([
            #     [0, 1, 2, 3],  # 第0批次，第1通道，第2行，第3列
            #     [1, 0, 1, 2],  # 第1批次，第0通道，第1行，第2列
            #     [1, 2, 3, 1]   # 第1批次，第2通道，第3行，第1列 
            seg_pos = seg_ind[spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]]
            # 重点代码:
                # spike_pos记录了哪些位置发放了脉冲
                # seg_pos = tensor([1, 2, 1])知道有哪些脉冲 是第几个脉冲,一个N*1的张量
                # seg_ind其元素表示每个位置已经累计的脉冲数,
                # 例如seg_ind[1, 0, 1, 2] = 2  这个位置已经发放了2个脉冲
            valid_pos = seg_pos < self.Ts
            # 检查每个位置的段索引是否小于self.Ts
            seg_pos, spike_pos = seg_pos[valid_pos], spike_pos[valid_pos]
            # 使用布尔掩码同时筛选seg_pos和spike_pos
            # 只保留段索引小于self.Ts的位置
            if self.readout == 'sum':
                v = vmem_avg[spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]]
            elif self.readout == 'last':
                v = vmem[spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]]
            elif self.readout == 'avg':
                v = vmem_avg[spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]] / (
                        t - t_last[spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]])
            if self.spike_attach:
                v *= spike_last[spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]]
            aggregation[seg_pos, spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]] += v
            seg_ind[spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]] += 1
            t_last[spike_pos[:, 0], spike_pos[:, 1], spike_pos[:, 2], spike_pos[:, 3]] = t
            vmem_avg[spike_last.bool()] = 0
            if record:
                t_record.append(t_last.clone())
            if seg_ind.min() >= self.Ts:
                break
        # handle the remained segment with no spikes in the last time step
        # 这段代码处理的是从未发放过脉冲的位置，这些位置的vmem_avg从未被重置，包含了整个时间序列的累积值
        
        no_spike_pos = (1 - spike_last).nonzero()
        seg_pos = seg_ind[no_spike_pos[:, 0], no_spike_pos[:, 1], no_spike_pos[:, 2], no_spike_pos[:, 3]]
        valid_pos = seg_pos < self.Ts
        seg_pos, no_spike_pos = seg_pos[valid_pos], no_spike_pos[valid_pos]
        if self.readout == 'sum':
            v = vmem_avg[no_spike_pos[:, 0], no_spike_pos[:, 1], no_spike_pos[:, 2], no_spike_pos[:, 3]]
        elif self.readout == 'last':
            v = vmem[no_spike_pos[:, 0], no_spike_pos[:, 1], no_spike_pos[:, 2], no_spike_pos[:, 3]]
        elif self.readout == 'avg':
            v = vmem_avg[no_spike_pos[:, 0], no_spike_pos[:, 1], no_spike_pos[:, 2], no_spike_pos[:, 3]] / (
                    actual_nb_steps - 1 - t_last[
                no_spike_pos[:, 0], no_spike_pos[:, 1], no_spike_pos[:, 2], no_spike_pos[:, 3]])
        if self.write_zero:
            v *= 0
        aggregation[seg_pos, no_spike_pos[:, 0], no_spike_pos[:, 1], no_spike_pos[:, 2], no_spike_pos[:, 3]] += v
        if self.abs:
            # print('use abs')
            aggregation = torch.nn.functional.relu(aggregation)
        if record:
            return aggregation, torch.stack(t_record, axis=0)
        elif v_record:
            return aggregation, torch.concatenate(v_record_list)
        else:
            return aggregation


class SpikingEmbedding(nn.Module):
    def __init__(self, kernel_size, in_channel=2, out_channel=2, readout='sum', relu=False, depth=1, **kwargs_spikes):
        super(SpikingEmbedding, self).__init__()
        self.kernel_size = kernel_size
        self.out_channel = out_channel  # 保存out_channel用于初始化
        self.kwargs_spikes = kwargs_spikes
        self.readout = readout
        self.relu = relu
        self.depth = depth
        self.nb_steps = kwargs_spikes['nb_steps'] if 'Tm' not in kwargs_spikes else kwargs_spikes['Tm']
        self.thresh = kwargs_spikes['thresh']
        self.vreset = copy.deepcopy(kwargs_spikes['vreset'])
        self.act_fun = copy.deepcopy(self.warp_spike_fn(self.kwargs_spikes['spike_fn']))
        #                           nb_steps=self.nb_steps)
        self.input_conv = tdLayer(self.build_conv(in_channel, out_channel * 2, kernel_size, depth=self.depth),
                                  nb_steps=self.nb_steps)
        self.gate_conv = self.build_conv(out_channel, out_channel * 2, kernel_size, depth=self.depth)

        self._init_weight()

    def warp_spike_fn(self, spike_fn):
        if isinstance(spike_fn, nn.Module):
            return copy.deepcopy(spike_fn)
        elif issubclass(spike_fn, torch.autograd.Function):
            return spike_fn.apply
        elif issubclass(spike_fn, torch.nn.Module):
            return spike_fn()

    def build_conv(self, in_channel, out_channel, kernel_size, depth=1):
        convs = [nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2)]
        for _ in range(depth - 1):
            convs.append(nn.ReLU(inplace=True))
            convs.append(nn.Conv2d(out_channel, out_channel, kernel_size, padding=kernel_size // 2))
        return nn.Sequential(*convs)

    def _init_weight(self):
        for m in self.input_conv.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
        for m in self.gate_conv.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='sigmoid')

    def update(self, vmem, gate, current):
        vmem_noreset = gate * vmem + current
        spike = self.act_fun(vmem_noreset - self.thresh)
        if self.vreset is None:
            vmem_update = vmem_noreset - self.thresh * spike
        else:
            vmem_update = vmem_noreset * (1 - spike) + self.vreset * spike
        return vmem_update, vmem_noreset, spike

    def forward(self, events):
        shape = None
        if events.dim() < 5:  # handle with the input for prameter registering
            events, _ = torch.broadcast_tensors(events, torch.zeros((self.nb_steps,) + events.shape))
        elif events.dim() > 5:  # handle with the input for prameter registering
            shape = events.shape[:-4]
            events = events.flatten(end_dim=-5)
            events = events.transpose(0, 1)
        else:
            events = events.transpose(0, 1)
        indices = torch.arange(events.size(0) - 1, -1, -1).to(events.device)
        events = torch.index_select(events, 0, indices)
        input = self.input_conv(events)
        gs_in, cs_in = input.chunk(2, dim=-3)
        # 内存初始化：使用out_channel维度初始化spike_last和vmem
        B, _, H, W = gs_in[0].shape
        spike_last = torch.zeros(B, self.out_channel, H, W, device=gs_in.device, dtype=gs_in.dtype)
        vmem = torch.zeros_like(spike_last)
        vmem_sum = 0
        # 修复索引越界：使用实际events的时间维度而不是self.nb_steps
        actual_nb_steps = min(self.nb_steps, events.size(0))
        for t in range(actual_nb_steps):
            state = self.gate_conv(spike_last)
            g_rec, c_rec = state.chunk(2, dim=-3)
            gate = torch.sigmoid(gs_in[t] + g_rec)
            current = (cs_in[t] + c_rec)
            vmem, vmem_noreset, spike_last = self.update(vmem, gate, current)
            vmem_sum += vmem_noreset
        if shape is not None:  # handle with the input for prameter registering
            vmem = vmem.view(shape + vmem.shape[1:])
            vmem = vmem.transpose(0, 1)

        if self.readout == 'sum':
            aggregation = vmem_sum
        elif self.readout == 'last':
            aggregation = vmem
        else:
            raise NotImplementedError
        if self.relu:
            aggregation = torch.nn.functional.relu(aggregation)
        return aggregation
    
class MultiScale(nn.Module):
    def __init__(self, kernel_size, in_channel=2, out_channel=2, Ts=1, K_threshold=3, 
                 multiscale_kernel_size=3,depth=1,
                 split=False, spike_attach=True, write_zero=True, abs=False,
                readout='sum',   **kwargs_spikes):
        super().__init__()
        # 处理好的事件流输入进多尺度处理网络
        # 经过空间尺度和fsn机制处理后得到的特征图，包含了空间和时空连续性信息
        # (B, 2, H, W)，2通道分别是空间尺度特征和时空连续性特征
        self.multiscale_processor = MultiScaleProcessor(
            K=K_threshold, 
            kernel_size=multiscale_kernel_size
        )
        # 控制统计日志输出的开关与频率
        self.log_stats = False
        self.log_interval = 20
        self._log_counter = 0
        
        # 自适应分支：基于RSNN的时序处理，输出与多尺度分支相同空间维度
        # (B, out_channel, H, W)
        self.adaptive_embedding = AdaptiveRSNNEmbedding(
            kernel_size=kernel_size, 
            in_channel=in_channel,      
            out_channel=out_channel,
            Ts=Ts,
            split=split,
            spike_attach=spike_attach,
            write_zero=write_zero,
            abs=abs,
            depth=depth,
            readout=readout,
            **kwargs_spikes
        )
        
        # GroupNorm 作用于 (N, C, H, W)，
        # forward 里把 (Ts,B,C,H,W) reshape 成 (Ts*B,C,H,W)
        # 此处分组数量为1,即 LayerNorm 效果，适合处理图与图之间差别较大、样本不相同分布的情况
        # 但当通道数较多时，适当增加分组数量可以
        gn_groups = 1 if out_channel < 4 else min(4, out_channel)
        self.adapt_norm = nn.GroupNorm(num_groups=gn_groups, num_channels=out_channel, eps=1e-5, affine=True)

        # 1x1x1 Conv3d: (Ts,B,C,H,W) 里对通道做线性变换，帮助网络自动调尺度/通道相关性
        self.adapt_proj = nn.Conv3d(out_channel, out_channel, kernel_size=1, bias=True)
        
        # 卷积后标准化处理 (仍然对 (N,C,H,W) 做)
        self.adapt_norm_after = nn.GroupNorm(num_groups=gn_groups, num_channels=out_channel, eps=1e-5, affine=True)
        
        # multiscale分支标准化处理
        self.ms_norm = nn.GroupNorm(num_groups=1, num_channels=2, eps=1e-5, affine=True)
            
    def forward(self, events, record=False, v_record=False):
        """
        输入: events (Tm, B, C, H, W)
        输出: enhanced_features (Ts, B, out_channel, H, W)
        """ 
        Ts=self.adaptive_embedding.Ts
        
        multiscale_features = self.multiscale_processor(events)  # (B, 2, H, W)
        
        multiscale_expanded = multiscale_features.unsqueeze(0).expand(
            Ts, -1, -1, -1, -1
        ) # (Ts, B, 2, H, W)
        
        # multiscale分支标准化处理
        Ts_ms, B_ms, C_ms, H_ms, W_ms = multiscale_expanded.shape
        ms = multiscale_expanded.contiguous().view(Ts_ms * B_ms, C_ms, H_ms, W_ms)
        ms = self.ms_norm(ms)
        multiscale_expanded = ms.view(Ts_ms, B_ms, C_ms, H_ms, W_ms)
        
        
        adaptive = self.adaptive_embedding(events, record=record, v_record=v_record)  # (Ts, B, out_channel, H, W) or tuple
        
        # 对(N,C,H,W)进行标准化处理, 融合Ts和B
        # 图与图之间差别较大，样本不相同分布
        Ts, B, C, H, W = adaptive.shape
        x = adaptive.permute(0, 1, 2, 3, 4).contiguous().view(Ts * B, C, H, W)  # (Ts*B, C, H, W)
        x = self.adapt_norm(x)
        x = x.view(Ts, B, C, H, W)

        # 2) 1x1x1 Conv3d 进一步融合时序和批次维度的信息，帮助网络自动调整尺度和通道相关性
        x = x.permute(1, 2, 0, 3, 4).contiguous()          # (B,C,Ts,H,W)
        x = self.adapt_proj(x)                              # (B,C,Ts,H,W)
        # adaptive_feat = x.permute(2, 0, 1, 3, 4).contiguous()# (Ts,B,C,H,W)
        
        # 卷积后标准化处理
        x2 = x.permute(2, 0, 1, 3, 4).contiguous().view(Ts * B, C, H, W)
        x2 = self.adapt_norm_after(x2)
        adaptive_feat = x2.view(Ts, B, C, H, W)
        
        # 激活函数限制范围，防止数值爆炸，软裁剪
        adaptive_feat = 10.0 * torch.tanh(adaptive_feat / 10.0)
        
        # 拼接得到最后结果
        enhance_features=torch.cat([adaptive_feat, multiscale_expanded], dim=2)  # (Ts, B, out_channel+2, H, W)

        # 可选的通道统计打印：均值/方差/最值/非零比例/饱和比例
        if self.log_stats:
            self._log_counter += 1
            if self._log_counter % max(self.log_interval, 1) == 0:
                with torch.no_grad():
                    # 展平除通道外所有维度: (C, N)
                    flat = enhance_features.permute(2, 0, 1, 3, 4).reshape(enhance_features.size(2), -1)
                    means = flat.mean(dim=1)
                    stds = flat.std(dim=1)
                    mins = flat.min(dim=1).values
                    maxs = flat.max(dim=1).values
                    nonzero = (flat.abs() > 1e-6).float().mean(dim=1)
                    # 饱和比例定义为接近该通道最大值的位置占比；若最大值为0则返回0
                    eps = 1e-6
                    sat_mask = (flat >= (maxs.unsqueeze(1) - eps))
                    sat_ratio = torch.where(
                        maxs.abs() > eps,
                        sat_mask.float().mean(dim=1),
                        torch.zeros_like(maxs)
                    )
                    ch_num = enhance_features.size(2)
                    print(f"[MultiScale] channel stats (C={ch_num})")
                    for idx in range(ch_num):
                        print(
                            f"  第{idx + 1}个通道: "
                            f"mean={means[idx].item():.6f}, "
                            f"std={stds[idx].item():.6f}, "
                            f"min={mins[idx].item():.6f}, "
                            f"max={maxs[idx].item():.6f}, "
                            f"nonzero_ratio={nonzero[idx].item():.6f}, "
                            f"sat_ratio={sat_ratio[idx].item():.6f}"
                        )

        return enhance_features