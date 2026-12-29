def build_mining_split(total_size, split_config, purge_gap):
    total_size = int(total_size)
    purge_gap = int(purge_gap)
    test_ratio = float(split_config["test_ratio"])
    valid_fraction = float(split_config["valid_fraction"])
    n_folds = int(split_config["n_folds"])
    wf_mode = str(split_config["wf_mode"])
    train_window = int(split_config["train_window"])
    min_segment_size = int(split_config["min_segment_size"])

    if test_ratio > 0.0:
        test_start = int(round(total_size * (1.0 - test_ratio)))
        if total_size - test_start < min_segment_size:
            raise ValueError(f"测试段样本不足，要求至少 {min_segment_size} 条，当前 {total_size - test_start} 条。")
        dev_end = test_start - purge_gap
    else:
        test_start = total_size
        dev_end = total_size
    if dev_end < 2 * min_segment_size:
        raise ValueError(f"开发段样本不足，当前 {dev_end} 条。")

    valid_total = int(dev_end * valid_fraction)
    valid_start = dev_end - valid_total
    block_size = valid_total // n_folds
    if block_size < min_segment_size:
        raise ValueError(f"单折验证段样本不足，要求至少 {min_segment_size} 条，当前 {block_size} 条。")

    fold_list = []
    for fold_index in range(n_folds):
        fold_valid_start = valid_start + fold_index * block_size
        fold_valid_end = dev_end if fold_index == n_folds - 1 else fold_valid_start + block_size
        fold_train_end = fold_valid_start - purge_gap
        fold_train_start = 0 if wf_mode == "expanding" else max(0, fold_train_end - train_window)
        if fold_train_end - fold_train_start < min_segment_size:
            raise ValueError(f"第 {fold_index + 1} 折训练段样本不足，当前 {fold_train_end - fold_train_start} 条。")
        fold_list.append(
            {
                "fold_id": fold_index + 1,
                "train": (int(fold_train_start), int(fold_train_end)),
                "valid": (int(fold_valid_start), int(fold_valid_end)),
            }
        )
    return {
        "total_size": total_size,
        "test_start": int(test_start),
        "dev_end": int(dev_end),
        "valid_start": int(valid_start),
        "purge_gap": purge_gap,
        "folds": fold_list,
    }
