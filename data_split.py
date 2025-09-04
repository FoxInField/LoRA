import os
import pandas as pd
from sklearn.model_selection import train_test_split

# 定义变量
dataset_dir = "architectural-styles-dataset"  # 数据集根目录
train_size = 2000  # 训练集样本数
test_size = 300  # 测试集样本数
custom_style = "Wuhan University" # 自定义类别名称
custom_train_ratio = 0.8  # Custom_style 的训练集比例
output_dir = "dataset_splits"  # 输出目录

# 收集数据
data = []
for style in os.listdir(dataset_dir):
    style_dir = os.path.join(dataset_dir, style)
    if os.path.isdir(style_dir):
        for img_file in os.listdir(style_dir):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                # 规范化路径，替换反斜杠为正斜杠
                img_path = os.path.join(style_dir, img_file).replace('\\', '/')
                data.append({"image_path": img_path, "text": style})

# 转换为 DataFrame
df = pd.DataFrame(data)

# 调试：检查所有类别和 Custom_style 数据
print("所有类别:", df['text'].unique())
custom_df = df[df['text'] == custom_style]
print(f"Custom_style 样本数: {len(custom_df)}")
if len(custom_df) == 0:
    print(f"警告: 未找到 {custom_style} 的数据，请检查目录是否存在或名称是否正确")

# 分离自定义类别和非自定义类别
other_df = df[df['text'] != custom_style]
custom_samples = len(custom_df)

# 按 80:20 划分 Custom_style 数据
if custom_samples > 0:
    custom_train_df, custom_test_df = train_test_split(
        custom_df,
        train_size=custom_train_ratio,
        random_state=42
    )
else:
    custom_train_df = pd.DataFrame(columns=["image_path", "text"])
    custom_test_df = pd.DataFrame(columns=["image_path", "text"])

custom_train_samples = len(custom_train_df)
custom_test_samples = len(custom_test_df)
print(f"Custom_style 训练集样本: {custom_train_samples}, 测试集样本: {custom_test_samples}")

# 检查数据量
total_samples = len(df)
if train_size + test_size > total_samples:
    raise ValueError(f"Requested samples (train: {train_size}, test: {test_size}) exceed total samples ({total_samples})")
if train_size < custom_train_samples:
    raise ValueError(f"Train size ({train_size}) must be at least equal to Custom_style training samples ({custom_train_samples})")
if test_size < custom_test_samples:
    raise ValueError(f"Test size ({test_size}) must be at least equal to Custom_style test samples ({custom_test_samples})")

# 从非自定义类别中划分剩余的训练集和测试集
remaining_train_size = train_size - custom_train_samples
remaining_test_size = test_size - custom_test_samples
if remaining_train_size > len(other_df):
    raise ValueError(f"Not enough non-custom samples ({len(other_df)}) to fulfill remaining train size ({remaining_train_size})")
if remaining_test_size > len(other_df):
    raise ValueError(f"Not enough non-custom samples ({len(other_df)}) to fulfill remaining test size ({remaining_test_size})")

train_other_df, test_other_df = train_test_split(
    other_df,
    train_size=remaining_train_size,
    test_size=remaining_test_size,
    stratify=other_df['text'],
    random_state=42
)

# 合并训练集和测试集
train_df = pd.concat([custom_train_df, train_other_df])
test_df = pd.concat([custom_test_df, test_other_df])

# 打乱训练集和测试集
train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 保存结果
train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

print(f"训练集大小: {len(train_df)} (包括 {custom_train_samples} 个 {custom_style} 样本)")
print(f"测试集大小: {len(test_df)} (包括 {custom_test_samples} 个 {custom_style} 样本)")
print(f"数据集已保存至: {output_dir}")