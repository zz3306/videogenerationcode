import os
import sys
import argparse
import shutil
import time
import cv2
import numpy as np
from gradio_client import Client, handle_file
from huggingface_hub import HfApi
from openai import OpenAI
from dotenv import load_dotenv

# ————————————————
# 配置 & 客户端初始化
# ————————————————
load_dotenv(dotenv_path="C:/Users/12064/Desktop/VideoAPI/env")
openAI_api_key      = os.getenv("OPENAI_API_KEY")
huggingface_api_key = os.getenv("HUGGINGFACE_API_KEY")
client              = OpenAI(api_key=openAI_api_key)

# ————————————————
# 下载本地图片并上传到 Hugging Face 数据集
# ————————————————
def faces_gdrive_to_hf():
    faces_dir   = "C:/Users/12064/Desktop/faces"
    found_image = None

    for filename in os.listdir(faces_dir):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            found_image = filename
            break

    if not found_image:
        print("No image found in faces folder.")
        sys.exit(1)

    src_path  = os.path.join(faces_dir, found_image)
    dest_path = os.path.join(".", found_image)
    shutil.copy(src_path, dest_path)
    print(f"Downloaded: {found_image}")

    api = HfApi()
    api.upload_file(
        path_or_fileobj=dest_path,
        path_in_repo=found_image,
        repo_id="Starlucas0201/ComfyUI-faces",
        repo_type="dataset",
        token=huggingface_api_key
    )

    artist = os.path.splitext(found_image)[0]
    return dest_path, artist

# ————————————————
# 生成小红书文案 & 英文视频提示词
# ————————————————
def generate_post_and_prompt(artist_name):
    # 文案
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": (
                "你是一位擅长创作小红书爆款内容的专家，专门撰写音乐人介绍类文章。请遵循以下步骤进行创作，以吸引用户并提升互动率。\n\n"
                "写作要求\n目标：以生动、有趣、引人入胜的方式介绍音乐人及其作品，激发用户的兴趣和讨论。\n\n"
                "风格：内容要轻松有趣、口语化，像和朋友聊天一样。\n\n"
                "互动性：结尾邀请读者留言互动。\n\n"
                "输出格式：\n标题\n[标题]\n\n正文\n[正文]\n\n标签：[标签]"
            )},
            {"role": "user",      "content": "Taylor Swift"},
            {"role": "assistant", "content": (
                "🎤霉霉的故事：从乡村小花到国际巨星✨\n\n"
                "💖她的每一次转型都掀起新的热潮，从乡村到流行，毫无违和感🎸。\n\n"
                "🤔你最喜欢她的哪首歌？欢迎留言分享！\n\n"
                "标签：#霉霉 #TaylorSwift #音乐故事 #流行巨星"
            )},
            {"role": "user",      "content": artist_name}
        ],
        temperature=1,
        max_tokens=2048,
        top_p=1
    )
    post_text = response.choices[0].message.content
    print("\n—— Generated Post Text ——")
    print(post_text)

    # 视频提示词
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": (
                "You are a helpful prompt generator. When given an artist's name, output a single-scene video prompt.\n"
                "The video follows the artist in a music-related activity in their genre. Use simple, direct language, don't expose the artist's name."
            )},
            {"role": "user",      "content": "Ludwig van Beethoven"},
            {"role": "assistant", "content": (
                "a man of intense focus, is seated at the piano, slightly moving with the music, his hands dancing on the keys."
            )},
            {"role": "user",      "content": artist_name}
        ],
        temperature=1,
        max_tokens=150,
        top_p=1
    )
    prompt = response.choices[0].message.content
    print("\n—— Generated Video Prompt ——")
    print(prompt)

    return post_text, prompt

# ————————————————
# 调用 Hugging Face Space 生成视频
# ————————————————
def generate_video(prompt, num_of_frames, link):
    client = Client(
        "starlucas0201/vedio-generation",
        hf_token=huggingface_api_key
    )
    result = client.predict(
        positive_prompt=prompt,
        num_frames=num_of_frames,
        input_image=handle_file(link),
        api_name="/generate_video",
    )
    print("\n[generate_video] result:", result)

    video_path     = result[0]["video"]
    thumbnail_path = result[1]

    output_dir = "C:/Users/12064/Desktop/huggingface"
    os.makedirs(output_dir, exist_ok=True)

    ts = time.strftime("%Y%m%d_%H%M%S")
    shutil.copy(video_path,      os.path.join(output_dir, f"output_{ts}.mp4"))
    shutil.copy(thumbnail_path,  os.path.join(output_dir, f"output_preview_{ts}.png"))

    print(f"[generate_video] Saved files with timestamp {ts}")
    return result

# ————————————————
# 黑屏检测
# ————————————————
def is_black_video(video_path, threshold=5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return True
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count == 0:
        cap.release()
        return True

    # 在 1/4、1/2、3/4 位置取样
    sample_indices = [
        frame_count // 4,
        frame_count // 2,
        (3 * frame_count) // 4
    ]
    brightness = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness.append(gray.mean())
    cap.release()

    if not brightness:
        return True

    return np.median(brightness) < threshold

# ————————————————
# 主程序：无限循环，直到生成非黑屏视频
# ————————————————
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate Xiaohongshu-style post and video for a music artist."
    )
    parser.add_argument("--frames", type=int, default=5, help="Number of video frames to generate")
    args = parser.parse_args()

    link, artist = faces_gdrive_to_hf()
    print(f"Artist: {artist}, Image: {link}")

    post_text, prompt = generate_post_and_prompt(artist)

    attempt = 1
    while True:
        print(f"\n[Loop] Attempt {attempt} – generating video…")
        try:
            result = generate_video(prompt, num_of_frames=args.frames, link=link)
        except Exception as e:
            print(f"[Loop] Error during generation: {e}. Retrying…")
            attempt += 1
            continue

        video_path = result[0].get("video", "")
        if not os.path.isfile(video_path):
            print(f"[Loop] ✖ File not found at {video_path}. Retrying…")
            attempt += 1
            continue

        if is_black_video(video_path):
            print(f"[Loop] ⚠️ Detected black video at {video_path}. Retrying…")
            attempt += 1
            continue

        print(f"[Loop] ✅ Success! Valid video saved: {video_path}")
        break

    # 最后，保存生成的文案
    with open("C:/Users/12064/Desktop/rednote_post.txt", "w", encoding="utf-8") as f:
        f.write(post_text + "\n")

    print("\nAll done.")
