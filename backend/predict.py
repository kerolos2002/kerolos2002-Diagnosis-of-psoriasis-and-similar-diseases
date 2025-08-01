import torch
from torchvision import transforms, models
from PIL import Image
import os

# نفس التحويلات المستخدمة في التدريب
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_image(image_path, model_path='skin_model.pth', device=None):
    """
    توقع صنف صورة جلدية باستخدام الموديل المدرب.
    :param image_path: مسار الصورة
    :param model_path: مسار ملف الموديل
    :param device: 'cuda' أو 'cpu' (يتم اختياره تلقائياً)
    :return: اسم الصنف المتوقع
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # تحميل الموديل والأصناف
    checkpoint = torch.load(model_path, map_location=device)
    model = models.resnet18()
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(checkpoint['classes']))
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    # تجهيز الصورة
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    # توقع
    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred = torch.max(outputs, 1)
    class_idx = pred.item()
    class_name = checkpoint['classes'][class_idx]
    return class_name

if __name__ == "__main__":
    img_path = input("اكتب مسار الصورة: ")
    result = predict_image(img_path)
    print(f"التشخيص المتوقع: {result}")
