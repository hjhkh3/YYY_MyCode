#!/bin/bash

export CUDA_VISIBLE_DEVICES=1,2,3

/home/jiaorunyi/miniconda3/envs/detection/bin/python /home/jiaorunyi/YYY_MyCode/tools/train_event.py \
    -n e-yolox-m \
    -expn Gen_multiscale_nonenorm_guolv \
    -b 24 \
    -d 3 \
    -c /home/jiaorunyi/YOLOX_outputs/Gen_multiscale_norm/best_ckpt.pth \
    data_name gen1 \
    max_epoch 2 \
    data_num_workers 4 \
    T 3 \
    eval_interval 1 \
    print_interval 20 \
    embedding multiscale \
    basic_lr_per_img 0.00004167 \
    seed 80 \
    data_dir /data/jry/gen1 \
    num_classes 2 \
    scheduler fixed \
    spike_attach True \
    thresh 1 \
    readout sum \
    embedding_depth 2 \
    embedding_ksize 5 \
    multiscale_range 3 \
    write_zero True \
    use_spike True \
    spike_fn atan \
    eval_proph True \
    input_size "(640,640)" \
    test_size "(640,640)" \
    


