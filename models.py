import torch.nn as nn
import torch.nn.functional as F
import config

# class BaselineCNN(nn.Module):
#     # def __init__(self, num_classes=10):
#     #     super().__init__()
#     #     self.conv = nn.Conv2d(1, 16, 3, padding=1)
#     #     self.fc1 = nn.Linear(16 * 28 * 28, 64)
#     #     self.fc2 = nn.Linear(64, num_classes)

#     # def forward(self, x):
#     #     x = F.relu(self.conv(x))
#     #     x = x.view(x.size(0), -1)
#     #     x = F.relu(self.fc1(x))
#     #     return self.fc2(x)
#     def __init__(self, num_classes=10):
#         super(BaselineCNN, self).__init__()
#         self.conv1 = nn.Conv2d(1, 32, kernel_size=5, stride=1, padding=2)
#         self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
#         self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1, padding=2)
#         self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
#         self.fc1 = nn.Linear(7 * 7 * 64, 128)
#         self.fc2 = nn.Linear(128, 10) # Fixed output size: 10

#     def forward(self, x):
#         x = self.pool1(F.relu(self.conv1(x)))
#         x = self.pool2(F.relu(self.conv2(x)))
#         x = x.view(-1, 7 * 7 * 64)
#         x = F.relu(self.fc1(x))
#         return self.fc2(x)

class BaselineCNN(nn.Module):
    """
    Complex baseline CNN for fair comparison with MoE.
    
    Architecture:
    - 3 Convolutional blocks with BatchNorm and MaxPool
    - Dropout for regularization
    - 2 Fully connected layers
    
    This is a standard "production-grade" CNN for MNIST that should
    achieve 99%+ accuracy, providing a strong baseline.
    """
    def __init__(self, num_classes=10):
        super().__init__()
        
        # Conv Block 1: 1 -> 32 channels, 28x28 -> 14x14
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28x28 -> 14x14
            nn.Dropout2d(0.25)
        )
        
        # Conv Block 2: 32 -> 64 channels, 14x14 -> 7x7
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14 -> 7x7
            nn.Dropout2d(0.25)
        )
        
        # Conv Block 3: 64 -> 128 channels, 7x7 -> 3x3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7 -> 3x3
            nn.Dropout2d(0.25)
        )
        
        # Fully Connected layers
        self.fc = nn.Sequential(
            nn.Linear(128 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)  # Flatten: [B, 128*3*3]
        x = self.fc(x)
        return x


class ExpertCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.fc1 = nn.Linear(8 * 28 * 28, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# class ManagerNet(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.fc1 = nn.Linear(10, 32)
#         self.fc2 = nn.Linear(32, 10)

#     def forward(self, x):
#         x = F.relu(self.fc1(x))
#         return self.fc2(x)

class ManagerNet(nn.Module):
    """
    Image-based routing / gating network.

    Takes the input image and predicts, for each sample, a distribution
    over expert tasks. It does NOT see expert logits; it only sees the
    raw image, learning which task (subset of digits) is responsible.

    Input:  x  of shape [B, 1, 28, 28]
    Output: gating_logits of shape [B, NUM_TASKS]
    """
    def __init__(self, num_tasks=None):
        super().__init__()
        if num_tasks is None:
            num_tasks = config.NUM_TASKS
        self.num_tasks = num_tasks

        # Simple CNN to extract features from the image
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 28x28 -> 14x14

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),        # 14x14 -> 7x7
        )

        self.fc = nn.Sequential(
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_tasks)  # gating logits
        )

    def forward(self, x):
        # x: [B, 1, 28, 28]
        h = self.conv(x)
        h = h.view(h.size(0), -1)    # [B, 32*7*7]
        gating_logits = self.fc(h)   # [B, num_tasks]
        return gating_logits
