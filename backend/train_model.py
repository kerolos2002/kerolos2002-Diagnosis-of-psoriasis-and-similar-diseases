# تدريب موديل تصنيف صور للأمراض الجلدية
# يستخدم مكتبة torchvision و ResNet18 لتسريع التدريب وتحقيق دقة جيدة بسرعة

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

# إعداد المسارات
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(BASE_DIR, '../dataset_split_1200/train')
val_dir = os.path.join(BASE_DIR, '../dataset_split_1200/val')

# إعداد التحويلات (تصغير الصور + تطبيع)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# تحميل البيانات
train_data = datasets.ImageFolder(train_dir, transform=transform)
val_data = datasets.ImageFolder(val_dir, transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=2)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False, num_workers=2)

if __name__ == "__main__":
    print("بدأ تشغيل تدريب الموديل...")  # إضافة هذه السطر للتأكد من بدء التنفيذ
    # تحميل موديل جاهز (ResNet18)
    model = models.resnet18(weights='IMAGENET1K_V1')
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(train_data.classes))

    # استخدام GPU إذا متاح
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    # إعداد الخسارة والمُحسّن
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0008)

    # التدريب
    best_acc = 0
    for epoch in range(7):  # عدد epochs قليل لتسريع التدريب
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        total_batches = len(train_loader)
        print(f"\n=== Epoch {epoch+1}/{7} ===")
        start_time = time.time()
        for batch_idx, (images, labels) in enumerate(train_loader, 1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels).item()
            total_samples += images.size(0)

            elapsed = time.time() - start_time
            batches_left = total_batches - batch_idx
            if batch_idx > 0:
                eta = (elapsed / batch_idx) * batches_left
            else:
                eta = 0
            train_acc = running_corrects / total_samples * 100
            # طباعة تقدم كل batch
            print(
                f"Epoch {epoch+1} | Batch {batch_idx}/{total_batches} | "
                f"Loss: {loss.item():.4f} | Acc: {train_acc:.2f}% | ETA: {int(eta)}s"
            )  # احذف end='\r' ليظهر كل batch في سطر جديد
        epoch_loss = running_loss / len(train_loader.dataset)
        print()  # سطر جديد بعد انتهاء الـ epoch

        # التحقق على val
        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                preds.extend(predicted.cpu().numpy())
                targets.extend(labels.cpu().numpy())
        acc = accuracy_score(targets, preds)
        print(f"Epoch {epoch+1}: Loss={epoch_loss:.4f}, Val Acc={acc*100:.2f}%")
        if acc > best_acc:
            best_acc = acc
            torch.save({'model_state_dict': model.state_dict(), 'classes': train_data.classes}, 'skin_model.pth')

        epoch_time = time.time() - start_time
        print(f"زمن الـ epoch: {int(epoch_time)} ثانية (~{epoch_time/60:.1f} دقيقة)")

    print(f'Best Validation Accuracy: {best_acc*100:.2f}%')
    print('تم حفظ أفضل موديل في skin_model.pth')
    print('تم حفظ أفضل موديل في skin_model.pth')
