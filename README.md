ruhe_深度学习目标检测使用yolov8训练考试行为课堂行为检测数据集，_识别考试学生作弊行为检测 头部和手部检测判定是否作弊，并构建自己的权重文件_![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f0d1ad43a418432cb96fed6ce3278980.png)

考试作弊行为识别检测数据集 YOLO目标检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0dc5a950ed7143ce8ab74fef2034cf7b.png)
考试作弊行为识别检测数据集 YOLO目标检测数据集

4 kind Labels and 32149 labels in total:
['0'， '1'，'2'， '3']
标注名称以及数量:
0：17797
1：2383
2：9822
3：2147

标注名称以及数量:
Hand- Normalrotation : 8481
Hand- Normalrotationtrack_ idkeyframe : 1527
Hand- Suspiciousrotation : 1689
Hand- normalrotation : 6525 
Hand_ normalrotation : 2613
Head- Normalrotation : 5676
Head- Normalrotationtrack_ idkeyframe : 420
Head- Suspiciousrotation : 720
Head- normalrotation : 4353
Head_ normalrotation : 1335
Head_ suspisciousrotation: 156

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7b87d81c01514a319fd9f53909b38e4d.png)

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bce17565894c41878ac8fa9260b73369.png)
      基于考试作弊行为识别检测数据集进行目标检测任务。数据集包含多种标签，并且已经标注为YOLO (TXT) 格式。以下是详细的步骤，包括数据准备、模型训练和评估。

文章内容及代码仅供参考：

### 环境准备

确保您已经安装了以下软件和库：
- Python 3.8 或更高版本
- PyTorch 1.9 或更高版本
- torchvision 0.10 或更高版本
- OpenCV
- numpy
- pandas
- matplotlib
- albumentations（用于数据增强）

您可以使用以下命令安装所需的Python库：

```bash
pip install torch torchvision opencv-python numpy pandas matplotlib albumentations ultralytics
```

### 数据集准备

假设您的数据集已经按照YOLO格式组织好，并且包含训练集、验证集和测试集。以下是数据集的预期结构：

```
datasets/
└── exam_cheating_detection/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

同时，有一个 `classes.txt` 文件包含类别名称，每行一个类别名称。

#### 类别文件 (`classes.txt`)

根据提供的标注名称，整理出以下类别：

```
Hand-Normalrotation
Hand-Normalrotationtrack-idkeyframe
Hand-Suspiciousrotation
Head-Normalrotation
Head-Normalrotationtrack-idkeyframe
Head-Suspiciousrotation
Head-normalrotation
Head_ normalrotation
Head-suspisciousrotation
```

### 划分数据集的脚本

假设您已经有了一个脚本来划分数据集，我们将其命名为 `split_dataset.py`。以下是一个示例脚本：

```python
[<title="Data Splitting Script">]
import os
import shutil
import random
from sklearn.model_selection import train_test_split

def create_directory_structure(root_dir):
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(root_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(root_dir, 'labels', split), exist_ok=True)

def move_files(source_img_dir, source_label_dir, dest_img_dir, dest_label_dir, files):
    for file in files:
        img_file = f"{file}.jpg"
        label_file = f"{file}.txt"
        shutil.move(os.path.join(source_img_dir, img_file), os.path.join(dest_img_dir, img_file))
        shutil.move(os.path.join(source_label_dir, label_file), os.path.join(dest_label_dir, label_file))

def split_dataset(data_root, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    image_files = [os.path.splitext(f)[0] for f in os.listdir(os.path.join(data_root, 'images')) if f.endswith('.jpg')]
    
    # Shuffle the files
    random.shuffle(image_files)
    
    # Split the files
    train_files, temp_files = train_test_split(image_files, test_size=(1 - train_ratio))
    val_files, test_files = train_test_split(temp_files, test_size=test_ratio / (val_ratio + test_ratio))
    
    # Move files to respective directories
    move_files(os.path.join(data_root, 'images'), os.path.join(data_root, 'labels'),
               os.path.join(data_root, 'images/train'), os.path.join(data_root, 'labels/train'), train_files)
    move_files(os.path.join(data_root, 'images'), os.path.join(data_root, 'labels'),
               os.path.join(data_root, 'images/val'), os.path.join(data_root, 'labels/val'), val_files)
    move_files(os.path.join(data_root, 'images'), os.path.join(data_root, 'labels'),
               os.path.join(data_root, 'images/test'), os.path.join(data_root, 'labels/test'), test_files)

if __name__ == '__main__':
    data_root = '../datasets/exam_cheating_detection/'
    create_directory_structure(data_root)
    split_dataset(data_root)
```

### 模型训练

我们将使用YOLOv8进行训练。首先，克隆YOLOv8仓库并设置环境。

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
pip install -r requirements.txt
```

#### 准备配置文件

创建一个 `data.yaml` 文件来定义数据集路径和类别：

```yaml
[<title="YOLOv8 Data Configuration File">]
train: ../datasets/exam_cheating_detection/images/train/
val: ../datasets/exam_cheating_detection/images/val/

nc: 9  # number of classes
names: [
    'Hand-Normalrotation',
    'Hand-Normalrotationtrack-idkeyframe',
    'Hand-Suspiciousrotation',
    'Head-Normalrotation',
    'Head-Normalrotationtrack-idkeyframe',
    'Head-Suspiciousrotation',
    'Head-normalrotation',
    'Head_ normalrotation',
    'Head-suspisciousrotation'
]  # list of class names
```

#### 训练模型

使用以下命令开始训练：

```bash
yolo task=detect mode=train model=yolov8n.pt data=data.yaml epochs=50 imgsz=640 batch=16
```

### 结果评估

训练完成后，可以使用以下命令评估模型性能：

```bash
yolo task=detect mode=val model=runs/detect/train/weights/best.pt data=data.yaml
```

### 使用说明

1. **配置路径**：
   - 确保 `datasets/exam_cheating_detection/` 目录结构正确。
   - 确保 `data.yaml` 中的路径和类别名称正确。

2. **运行脚本**：
   - 在终端中依次运行数据分割脚本、训练脚本和评估脚本。

3. **注意事项**：
   - 根据需要调整超参数和训练设置。
   - 可以通过修改 `model` 参数来选择不同的YOLOv8模型架构（如 `yolov8s.pt`, `yolov8m.pt`, `yolov8l.pt`, `yolov8x.pt`）。

### 示例

假设您的数据集文件夹结构如下：
```
datasets/
└── exam_cheating_detection/
    ├── images/
    │   ├── all/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── all/
        ├── train/
        ├── val/
        └── test/
```

并且 `all/` 目录包含所有的图片和对应的TXT标注文件。运行上述脚本后，您可以查看训练日志和最终的模型权重文件。


