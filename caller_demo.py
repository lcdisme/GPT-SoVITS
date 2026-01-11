import subprocess
import sys
import os

# ================= 配置区域 =================

# 1. 指定 TTS 项目的 Python 解释器路径
# 这里填写主要项目(TTS)所在的虚拟环境 Python 路径
# 如果无法确定，可以在 TTS 项目中运行 `which python` 获取
TTS_PYTHON_PATH = "/Users/lichengdou/opt/anaconda3/envs/tts/bin/python" 

# 2. 指定 local_inference.py 的绝对路径
TTS_SCRIPT_PATH = "/Users/lichengdou/PycharmProjects/pythonProject/tts/local_inference.py"

# 3. 输入参数
TEXT = """“
1. 认知革命：虚构故事带来的大规模协作（The Power of Gossip and Myth）
在生物学上，智人的脑容量并没有比尼安德特人有压倒性优势，但智人完成了一次“软件升级”，即认知革命。赫拉利提出了一个核心模型：人类生活在“双重现实”中。一重是客观现实（如河流、狮子、岩石），另一重则是“想象的现实”。
什么是想象的现实？国家、法律、人权、金钱，甚至有限公司。赫拉利举了一个极其精彩的例子——标致汽车（Peugeot）。如果所有的标致车都被销毁，工厂倒闭，工人离职，标致公司依然存在，因为它是一个法律上的虚构概念。这种“讲故事”的能力极其关键，因为它让陌生人之间能够产生信任。尼安德特人的协作上限是150人（邓巴数），而智人只要相信同一个神、同一种主义或同一种货币，就能让成千上万的人为了一个目标协作。这就是智人征服世界的终极武器：我们通过虚构故事，实现了跨越血缘的大规模协作。这不由得让我们联想到《自私的基因》中提到的模因（Meme）理论，人类文明的进步本质上是文化基因的指数级复制。
"""
OUTPUT_WAV = "output_subprocess.wav"
OUTPUT_SRT = "output_subprocess.srt"  # 指定字幕输出路径

# ===========================================

def generate_speech(text, output_path, output_srt_path=None):
    """
    通过子进程调用 TTS 脚本即用即走
    """
    cmd = [
        TTS_PYTHON_PATH, 
        TTS_SCRIPT_PATH,
        "--text", text,
        "--output", output_path,
        "--lang", "zh",
        "--split_method", "cut6"
    ]
    
    if output_srt_path:
        cmd.extend(["--output_srt", output_srt_path])
    
    print(f"Executing: {' '.join(cmd)}")
    print("-" * 50)
    
    
    # 准备环境变量
    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    try:
        # 使用 subprocess.run 同步执行
        # capture_output=True 可以捕获 stdout/stderr
        result = subprocess.run(
            cmd, 
            capture_output=True, 
            text=True, 
            check=True, # 如果返回码非0则抛出异常
            env=env     # 传入环境变量
        )
        
        # 打印 TTS 脚本的输出日志
        print("STDOUT:", result.stdout)
        
        if os.path.exists(output_path):
            print(f"✅ Audio generated successfully at: {output_path}")
        else:
            print("❌ Initial check failed: Output file not found.")
            
    except subprocess.CalledProcessError as e:
        print("❌ Execution failed!")
        print("STDERR:", e.stderr)
        print("STDOUT:", e.stdout)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")

if __name__ == "__main__":
    generate_speech(TEXT, OUTPUT_WAV, OUTPUT_SRT)
