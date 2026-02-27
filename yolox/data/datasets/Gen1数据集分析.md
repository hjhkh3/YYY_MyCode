访问GEN1数据集的一个样本时，处理流程是：
    首先访问：__getitem__(item)函数
        解析索引：file, time = self.resolve_index(item)
        获取事件名称：event_name = self.get_sample_resp(file, time)
        获取标签：label = self.labels[file][time]
        生成时间切片：frames = self.generate_slices(file, time, self.slice_args['num_slice'], self.continuous)
        数据增强：frames, bboxes = self.get_random_data(...)
        返回处理后的帧数据
    然后进行生成generate_slices:从事件流中生成固定数量的时间切片 slice参数控制t的数值 
        如果continuous=True：使用search_events和agrregate
        如果continuous=False：使用search_event_aggregation 
            search_event_aggregation:
                获取标签：label = self.labels[file][time]
                获取事件，聚合事件
                    二者的不一样：continuous=True：基于物理时间戳计算，使用实际的时间窗口
                    continuous=False：基于索引计算，使用预定义的标签索引(一个时间窗指引 一个标签指引)
                    从而引出extra_labels函数
    最基层的是聚合函数agrregate
        根据方法选择不同的聚合策略：'sum'、'voxel_grid'、'micro_sum'等
        如果方法是'micro_sum'或'timesurface'：先调用slice_events切分事件