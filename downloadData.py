import os
import requests
from duckduckgo_search import DDGS
from PIL import Image
from io import BytesIO
from tqdm import tqdm

# 要搜索的大学及图片数量
universities = {
    "Wuhan University": 100,
}


# 创建保存图片的主目录
os.makedirs("university_images", exist_ok=True)

# 下载图片的函数
def download_image(url, save_path):
    try:
        response = requests.get(url, timeout=10)
        image = Image.open(BytesIO(response.content))
        image.convert("RGB").save(save_path, format="JPEG")
        return True
    except Exception:
        return False

# 使用 DuckDuckGo 搜索图片
def search_and_download(keyword, num_images, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    with DDGS() as ddgs:
        results = ddgs.images(keyword, max_results=num_images * 3)
        count = 0
        for result in tqdm(results, desc=f"Downloading {keyword}"):
            url = result["image"]
            save_path = os.path.join(save_dir, f"{keyword}_{count+1}.jpg")
            if download_image(url, save_path):
                count += 1
            if count >= num_images:
                break

# 下载每个大学的图片
for university, num in universities.items():
    save_path = os.path.join("university_images", university)
    search_and_download(university, num, save_path)

print("✅ 所有图片下载完成！")
