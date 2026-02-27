#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import os
import re
import cv2
import random
import struct
import math
import time as lib_time
import numpy as np
import torch
from loguru import logger
from tqdm import tqdm
from .datasets_wrapper import CacheDataset, cache_read_img, torchDataset
from utils.util import events_struct, make_structured_array
from utils.boxes import xyxy2xywh, xyxy2cxcywh
from yolox.utils.psee_loader.io.psee_loader import PSEELoader
from utils.cache import Cache
from .gen1_classes import GEN1_CLASSES
from utils.event_reps import timesurface_measure, count_measure, to_voxel_grid_numpy,to_voxel_cube_numpy,to_timesurface_numpy

# The following sequences would be discarded because all the labels would be removed after filtering:
dirs_to_ignore = {
    'gen1': ('17-04-06_09-57-37_6344500000_6404500000',
             '17-04-13_19-17-27_976500000_1036500000',
             '17-04-06_15-14-36_1159500000_1219500000',
             '17-04-11_15-13-23_122500000_182500000'),
    'gen4': (),
}


def ema_uptate(ema_dict, iter_dict):
    for k, v in iter_dict.items():
        if k not in ema_dict:
            ema_dict[k] = v
        else:
            ema_dict[k] = ema_dict[k] + v
    ema_dict['count'] += 1
    # print(ema_dict)
    return ema_dict

class GEN1Dataset(torchDataset):
    def __init__(self, data_path, input_size, random_aug=True, img_size=(240, 304), continuous=True,
                 slice_policy='fix_t',
                 cache_path=None, letterbox_image=True, map_val=False, format='cxcywh',
                 target_transform=None, class_names=GEN1_CLASSES,
                 **slice_args):  # todo: consider if merge slice_policy, num_slice, slice_args, continuous
        """
        :param data_path: path to the train/val/test part of gen1 dataset
        :param input_size: input size of the model
        :param random_aug: whether to use random augmentation
        :param img_size [h x w]: size of the raw sensor image
        :param continuous: whether to use continuous event streams for memory-based model
        :param num_slice: number of slices to generate from each event stream
        :param slice_policy: policy to slice the event stream
        :param cache_path: path to the cache file
        :param box_norm: whether to normalize the box coordinates to [0, 1]
        :param letterbox_image: whether to letterbox the image
        :param map_val: the mode for evaluating MAP
        :param format: the output format of the bounding box coordinates
        :param target_transform: the transform function with labels
        :param slice_args: arguments for slicing the event stream
        """
        super(GEN1Dataset, self).__init__()
        self.slice_policy = slice_policy
        self.slice_args = slice_args
        # self.cache = Cache(cache_path, max_size=200000)  # todo; write a cache dataset class for event steam
        self.data_path = data_path if isinstance(data_path, list) else [data_path]
        self.img_size = img_size
        self.input_size = input_size
        self.continuous = continuous
        self.random_aug = random_aug
        self.format = format
        self.target_transform = target_transform
        # self.box_norm = box_norm
        self.map_val = map_val
        self.letterbox_image = letterbox_image
        # labels = [ [events_per_timestamp, ... ], ... , [] x num_files ]
        self.files, self.labels, self.extra_labels = self.extract_labels(self.data_path)
        self.end_idx = np.array([len(label) for label in self.labels]).cumsum()
        self.sample_names = self.read_sample_name()
        self.class_names = class_names  # does not need the name2index as the raw info is all index
        self.profile = {"slicing time": 0, "augmentation time": 0, "map-post time": 0, "count": 0}
        # self.cache = self.cache_in(cache_path)

        # 调试：确认数据集实例真的被创建
        # print("数据集真实被构建")

    def cache_in(self, cache_path):
        self.cache = [None] * len(self)
        if cache_path == 'ram':
            logger.info('cache samples in RAM, it may take a while')
            for item in range(len(self)):
                # print("{}/{}".format(item, len(self)))
                file, time = self.resolve_index(item)
                event_name = self.get_sample_resp(file, time)
                # logger.info('Check index mapping: ', (label == self.check_mapping(item)).all())
                label = self.labels[file][time]
                lower_right_x, lower_right_y = label['x'] + label['w'], label['y'] + label['h']
                raw_bboxes = np.stack([label['x'], label['y'], lower_right_x, lower_right_y, label['class_id']],
                                      axis=-1)
                frames = self.generate_slices(file, time, self.slice_args['num_slice'], self.continuous)
                self.cache[item] = (event_name, raw_bboxes, frames)
            logger.info('finish caching samples in RAM')

        return self.cache

    def read_sample_name(self):
        # todo: fix this function
        sample_names = []
        for item in range(len(self)):
            file, time = self.resolve_index(item)
            event_name = self.get_sample_resp(file, time)
            sample_names.append(event_name)
        return sample_names

# 从事件流中生成固定数量的时间切片
    def  generate_slices(self, file, time, num_slice, continuous=False):
        frames = []
        if continuous:
            label = self.labels[file][time]
            timestamp = label[0]['t']
            time_window = self.slice_args['window']
            for prev_time in range(-num_slice + 1, 1):
                # logger.info('extract time {}'.format(timestamp + prev_time * (time_window[1] - time_window[0])))
                events = self.search_events(file, timestamp + prev_time * (time_window[1] - time_window[0]))
                prev_frame = self.agrregate(events, self.slice_args['aggregation'])
                frames.append(prev_frame)
        else:
            # t1 = lib_time.time()
            for prev_time in range(time - num_slice + 1, time + 1):
                prev_frame, _, _ = self.search_event_aggregation(file, prev_time)
                frames.append(prev_frame)
            # t2 = lib_time.time()
            # logger.info('extract time {}'.format(t2 - t1))
        # t2_ = lib_time.time()
        frames = np.stack(frames, 0)
        # t3 = lib_time.time()
        # logger.info('stack time {}'.format(t3 - t2_))
        return frames

    def find_nearst_t(self, events, t):
        pass

    def min_temporal_distance(self):
        name = []
        distance = []
        for item in range(len(self)):
            file, time = self.resolve_index(item)
            event_id = self.get_sample_resp(file, time)
            label = self.labels[file][time]

            video = PSEELoader(self.files[file].split('_bbox.npy')[0] + '_td.dat')
            # logger.info(label['t'][0])
            video.seek_time(int(label['t'][0]))
            video.seek_event(video.cur_event_count() - 1)
            event = video.load_n_events(1)
            name.append(event_id)
            distance.append(label['t'][0] - event['t'][0])
        return name, distance

    @CacheDataset.mosaic_getitem  # nothing just add a decorator for filtering the mosaic sign
    def __getitem__(self, item):
        t1 = lib_time.time()
        # if item in self.cache:
        #     event_name, raw_bboxes, frames = self.cache[item]
        # else:
        # print("用的是gen1的数据处理")
        file, time = self.resolve_index(item)
        event_name = self.get_sample_resp(file, time)
        # logger.info('Check index mapping: ', (label == self.check_mapping(item)).all())
        label = self.labels[file][time]
        lower_right_x, lower_right_y = label['x'] + label['w'], label['y'] + label['h']
        raw_bboxes = np.stack([label['x'], label['y'], lower_right_x, lower_right_y, label['class_id']], axis=-1)
        # t1 = lib_time.time()
        frames = self.generate_slices(file, time, self.slice_args['num_slice'], self.continuous)
        t2 = lib_time.time()
        # logger.info('{}-{}'.format(frames.min(), frames.max()))
        # logger.info('generate slices time: ', t2 - t1)
        squeeze = (frames.ndim > 4)
        if squeeze:
            macro, micro = frames.shape[:2]
            frames = frames.reshape(-1, *frames.shape[2:])
        if frames.shape[0] == 1:
            pass
        frames, bboxes = self.get_random_data(frames, raw_bboxes, input_shape=self.input_size,
                                              random=self.random_aug)  # todo: checkhere
        # t3 = lib_time.time()
        # logger.info('get random data time: ', t3 - t2)
        if squeeze:
            frames = frames.reshape(macro, micro, *frames.shape[1:])
        t3 = lib_time.time()
        # if self.box_norm:
        #     bboxes = self.normalize_box(bboxes)
        if self.map_val:
            raw_bboxes = self.reformat(raw_bboxes)
            # print("Before target_transform:", frames.shape)
            frames, raw_bboxes = self.target_transform(frames, raw_bboxes, self.input_size)
            # print("After target_transform:", frames.shape)
            t4 = lib_time.time()
            self.profile = ema_uptate(self.profile,
                                      {"slicing time": t2 - t1, "augmentation time": t3 - t2, "map-post time": t4 - t3})
            # logger.info(f"GEN1Dataset __getitem__ frames shape (map_val): {frames.shape}")
            return frames, raw_bboxes, self.img_size, self.sample_names.index(event_name)
        else:
            bboxes = self.reformat(bboxes)
            # print("before target_transform:", frames.shape)
            frames, bboxes = self.target_transform(frames, bboxes,
                                                   self.input_size)  # the format is adpated into that of yolox
            # print("after target_transform:", frames.shape)
            # logger.info(f"GEN1Dataset __getitem__ frames shape (train): {frames.shape}")
            return frames, bboxes, self.img_size, self.sample_names.index(event_name)

    def reformat(self, bboxes):
        if self.format == 'cxcywh':
            return xyxy2cxcywh(bboxes)
        if self.format == 'xywh':
            return xyxy2xywh((bboxes))

    def __len__(self):
        return sum([len(label) for label in self.labels])

    def get_sample_resp(self, file, time):
        return self.files[file].split('/')[-1].split('_bbox.npy')[0] + '_r' + str(np.array(time).item()) + '_a' + \
            str(self.labels[file][time][0]['t'])

# 在事件文件中查找指定时间戳的事件
    def search_events(self, file, timestamp):
        video = PSEELoader(self.files[file].split('_bbox.npy')[0] + '_td.dat')
        video.seek_time(timestamp)
        if self.slice_policy == 'fix_t':
            time_window = self.slice_args['window']
            cur_timestamp = timestamp + time_window[0]
            zero_trigger = 0
            while True:
                video.seek_time(cur_timestamp)
                events = video.load_delta_t(time_window[1] - time_window[0])
                if len(events) > 0 or zero_trigger > self.slice_args[
                    'num_slice']: break  # todo: the important zero-trigger problem
                # logger.info('num slice: ', self.num_slice)
                zero_trigger += 1
                cur_timestamp -= (time_window[1] - time_window[0])
            return events
        elif self.slice_policy == 'fix_n':
            raise NotImplementedError('fix n policy is not provided')
        else:
            raise NotImplementedError('other slice policy is not provided')

    def search_event_aggregation(self, file, time):
        label = self.labels[file][time] if time >= 0 else self.extra_labels[file][time]
        event_id = self.get_sample_resp(file, time)
        # frame = self.cache.read(event_id)
        frame = None
        if frame is None:
            timestamp = label[0]['t']
            # t1 = lib_time.time()
            events = self.search_events(file, timestamp)
            frame = self.agrregate(events, self.slice_args['aggregation'])
            # t3 = lib_time.time()

            # self.cache.write(event_id, frame)
        return frame, label, event_id

    def resolve_index(self, index):
        file = np.searchsorted(self.end_idx, index, side='right')
        assert file < len(self.end_idx), "the index mapping exceeds the file limits"
        time = index - self.end_idx[file - 1] if file > 0 else index
        return file, time

    def extract_labels(self, label_pathes, type='.npy'):
        files = []
        discard_files = []
        for label_path in label_pathes:
            for file in (os.listdir(label_path)):
                if file.endswith(type) and re.split("_bbox|_td", file)[0] not in dirs_to_ignore['gen1']:
                    files += [os.path.join(label_path, file)]
                elif file.endswith(type) and re.split("_bbox|_td", file)[0] in dirs_to_ignore['gen1']:
                    discard_files += [os.path.join(label_path, file)]
        labels = []
        extra_labels = []
        num_bbox1 = 0
        num_bbox2 = 0
        for id, file in enumerate(files):
            # name_to_id[stream] = file_id
            labels.append([])
            extra_labels.append([])
            reader = PSEELoader(file)
            num_bbox1 += reader.event_count()
            labels_per_stamp = [reader.load_n_events(1)]
            while not reader.done:
                cur_label = reader.load_n_events(1)
                if cur_label['t'] > labels_per_stamp[-1]['t']:
                    labels[-1].append(np.concatenate(labels_per_stamp, axis=0))
                    labels_per_stamp = [cur_label]
                elif cur_label['t'] == labels_per_stamp[-1]['t']:
                    labels_per_stamp.append(cur_label)
                else:
                    raise NotImplementedError('The event time is not ascending')
            labels[-1].append(np.concatenate(labels_per_stamp, axis=0))
            num_bbox2 += sum([len(time_labels) for time_labels in labels[-1]])
        logger.info('>>> Bounding box verification: ', num_bbox1, num_bbox2)

        num_slice = self.slice_args['num_slice']
        if not self.continuous:
            for id in range(len(files)):
                extra_labels[id] = labels[id][:num_slice - 1]
                labels[id] = labels[id][num_slice - 1:]
            logger.info(
                '>>> Label Neighborhood: Adjusting beginning timestamp for {} slices processing'.format(num_slice))
        logger.info('>>> Continuous Neighborhood: Streaming {} slices processing'.format(num_slice))
        logger.info('>>> Discard {} Files after Filtering: {}'.format(len(discard_files), discard_files))
        return files, labels, extra_labels

    def slice_events(self, events, num_slice, overlap=0):
        # events = self.read_ATIS(data_path, is_stream=False)
        times = events["t"]
        if len(times) <= 0:
            return [None for i in range(num_slice)],0
        # logger.info(times.max(), times.min())
        time_window = (times[-1] - times[0]) // (
                num_slice * (1 - overlap) + overlap)  # todo: check here, ignore some special streams
        stride = (1 - overlap) * time_window
        window_start_times = np.arange(num_slice) * stride + times[0]
        window_end_times = window_start_times + time_window
        indices_start = np.searchsorted(times, window_start_times)
        indices_end = np.searchsorted(times, window_end_times)
        slices = [events[start:end] for start, end in list(zip(indices_start, indices_end))]
        # frames = np.stack([self.agrregate(slice) for slice in slices], axis=0)
        return slices,stride

# 用于将事件数据聚合成帧表示
    def agrregate(self, events, method):
        # logger.info(events)
        #最基本的事件计数 
        if method == 'sum':
            frame = np.zeros(shape=[2, self.img_size[0] * self.img_size[1]])  # todo: check the datatype here
            if events is None:
                # logger.info('Warning: representation without events')
                return frame.reshape((2, self.img_size[0], self.img_size[1]))
            x = events['x'].astype(int)  # avoid overflow
            y = events['y'].astype(int)
            p = events['p']
            # todo: simplify the following code with np.add.at
            mask = []
            mask.append(p == 0)
            mask.append(np.logical_not(mask[0]))
            # 极性掩码 0 和 1 分别表示负极性和正极性事件，划分
            for c in range(2):
                position = y[mask[c]] * self.img_size[1] + x[mask[c]]
                events_number_per_pos = np.bincount(position)
                frame[c][np.arange(events_number_per_pos.size)] += events_number_per_pos
            frame = frame.reshape((2, self.img_size[0], self.img_size[1]))
            # 添加后重塑为2hw的形状
        elif method == 'voxel_grid':
            # todo:  try to merge it into measure_func
            frame = to_voxel_grid_numpy(events, sensor_size=[self.img_size[1], self.img_size[0], 2],
                                        n_time_bins=self.slice_args['micro_slice'])
            # frame = frame / np.abs(frame).max()
        # 实现按照切片累计成帧的具体过程，输出维度(T,2,h,w)
        elif method == 'micro_sum':
            if events is None:
                # logger.info('Warning: representation without events')
                return np.zeros(shape=[self.slice_args['micro_slice'], 2, self.img_size[0], self.img_size[1]])
            slices,_ = self.slice_events(events, self.slice_args['micro_slice'])
            # slices是将事件数据划分为多个时间窗口，每个窗口包含一定数量的事件
            frame = np.stack([self.agrregate(slice, method='sum') for slice in slices])

        elif method == 'timesurface':
            # radius = 1
            if events is None:
                # logger.info('Warning: representation without events')
                return np.zeros(shape=[self.slice_args['micro_slice'], 2, self.img_size[0], self.img_size[1]])
            # print("!!!debug!!!",len(events))
            slices,dt = self.slice_events(events, self.slice_args['micro_slice'])
            frame = to_timesurface_numpy(slices, sensor_size=[self.img_size[1], self.img_size[0], 2],dt=dt,tau=50e3)

        elif method == 'voxel_cube':
            frame = to_voxel_cube_numpy(events, sensor_size=[self.img_size[1], self.img_size[0], 2],num_slices=self.slice_args['micro_slice'])

        return frame

    def check_mapping(self, item):
        cnt = 0
        for f in self.labels:
            for t in f:
                if cnt == item:
                    return t
                cnt = cnt + 1

    def normalize_box(self, box):
        """
        normalize coordinates of bbox into [0,1] and convert it into xyxy format
        """
        if len(box) != 0:
            box[:, [0, 2]] = box[:, [0, 2]] / self.input_size[1]
            box[:, [1, 3]] = box[:, [1, 3]] / self.input_size[0]

            box[:, 2:4] = box[:, 2:4] - box[:, 0:2]
            box[:, 0:2] = box[:, 0:2] + box[:, 2:4] / 2
        return box

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def batch_resize(self, images, dsize, interpolation):
        resize_images = []
        # logger.info(images.shape, dsize)
        for image in images:
            resize_images.append(cv2.resize(image, dsize=dsize, interpolation=interpolation))
        resize_images = np.stack(resize_images)
        if resize_images.ndim < images.ndim:
            resize_images = np.expand_dims(resize_images, axis=-1)
        return resize_images

    def get_random_data(self, frames, bboxes, input_shape, jitter=.1, random=True, center=False):
        nf, nc, ih, iw = frames.shape
        h, w = input_shape
        image = frames.transpose(0, 2, 3, 1)  # 将图片格式转为opencv格式
        box = np.array(bboxes, dtype=np.int64)
        if not random:
            if self.letterbox_image:
                scale = min(w / iw, h / ih)
                nw = int(iw * scale)
                nh = int(ih * scale)
                if center:
                    dx = (w - nw) // 2
                    dy = (h - nh) // 2
                else:
                    dx = 0
                    dy = 0
                # ---------------------------------#
                #   给Frame添加空条
                # ---------------------------------#
                # image = cv2.resize(image, dsize=(nw, nh), interpolation=cv2.INTER_CUBIC)
                image = self.batch_resize(image, dsize=(nw, nh), interpolation=cv2.INTER_LINEAR)
                new_image = np.zeros([nf, h, w, nc])
                new_image[:, dy:dy + nh, dx:dx + nw] = image
                # ---------------------------------#
                #   对真实框进行调整
                # ---------------------------------#
                if len(box) > 0:
                    np.random.shuffle(box)
                    box[:, [0, 2]] = box[:, [0, 2]] * nw / iw + dx
                    box[:, [1, 3]] = box[:, [1, 3]] * nh / ih + dy
                    box[:, 0:2][box[:, 0:2] < 0] = 0
                    box[:, 2][box[:, 2] > w] = w
                    box[:, 3][box[:, 3] > h] = h
                    box_w = box[:, 2] - box[:, 0]
                    box_h = box[:, 3] - box[:, 1]
                    box = box[np.logical_and(box_w > 1, box_h > 1)]  # discard invalid box
            else:
                # new_image = cv2.resize(image, dsize=(w, h), interpolation=cv2.INTER_CUBIC)
                new_image = self.batch_resize(image, dsize=(w, h), interpolation=cv2.INTER_LINEAR)
                if len(box) > 0:
                    # todo: adjust bbox coordinates
                    np.random.shuffle(box)
                    box[:, [0, 2]] = box[:, [0, 2]] * w / iw
                    box[:, [1, 3]] = box[:, [1, 3]] * h / ih
                    box[:, 0:2][box[:, 0:2] < 0] = 0
                    box[:, 2][box[:, 2] > w] = w
                    box[:, 3][box[:, 3] > h] = h
                    box_w = box[:, 2] - box[:, 0]
                    box_h = box[:, 3] - box[:, 1]
                    box = box[np.logical_and(box_w > 1, box_h > 1)]  # discard invalid box
            return np.transpose(new_image, (0, 3, 1, 2)), np.array(box, dtype=np.float32)

        # ------------------------------------------#
        #   对图像进行缩放并且进行长和宽的扭曲
        # ------------------------------------------#
        new_ar = iw / ih * self.rand(1 - jitter, 1 + jitter) / self.rand(1 - jitter, 1 + jitter)
        scale = self.rand(.4, 1)
        if new_ar < 1:
            nh = int(scale * h)
            nw = int(nh * new_ar)
        else:
            nw = int(scale * w)
            nh = int(nw / new_ar)
        # image = cv2.resize(image, dsize=(nw, nh), interpolation=cv2.INTER_CUBIC)
        # logger.info(image.shape, nw, nh)
        image = self.batch_resize(image, dsize=(nw, nh), interpolation=cv2.INTER_LINEAR)

        dx = int(self.rand(0, w - nw))
        dy = int(self.rand(0, h - nh))
        new_image = np.zeros([nf, h, w, nc])
        new_image[:, dy:dy + nh, dx:dx + nw] = image
        image = new_image
        flip = self.rand() < .5
        if flip: image = np.ascontiguousarray(image[:, :, ::-1, :])
        # ---------------------------------#
        #   对真实框进行调整
        # ---------------------------------#
        if len(box) > 0:
            np.random.shuffle(box)
            box[:, [0, 2]] = box[:, [0, 2]] * nw / iw + dx
            box[:, [1, 3]] = box[:, [1, 3]] * nh / ih + dy
            if flip: box[:, [0, 2]] = w - box[:, [2, 0]]
            box[:, 0:2][box[:, 0:2] < 0] = 0
            box[:, 2][box[:, 2] > w] = w
            box[:, 3][box[:, 3] > h] = h
            box_w = box[:, 2] - box[:, 0]
            box_h = box[:, 3] - box[:, 1]
            box = box[np.logical_and(box_w > 1, box_h > 1)]
        return np.transpose(image, (0, 3, 1, 2)), np.array(box, dtype=np.float32)


def gen1_collact_func(batch):
    frames, raw_bboxes, img_sizes, sample_ids = zip(*batch)
    # # imgs = torch.stack(imgs, dim=0)
    return torch.from_numpy(np.array(frames)), [torch.from_numpy(box) for box in raw_bboxes], np.array(
        img_sizes).transpose(), np.stack(sample_ids)

