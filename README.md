# Comic Iris Cut

五人美漫卡点视频生成器。让眼球在眼眶里转动，同时跟随画面右侧的瞳孔切换人物。从地球到黑瞳，从半脸到单眼，最后拉远到全身。

![五人画稿与眼部细节](comic-review/preview.png)

[配乐版](CS2-TOP5-v4.mp4) · [静音版](CS2-TOP5-v4-silent.mp4) · [分镜](CS2-frames-v4.jpg) · [镜头设计](v4/README.md) · [Codex Skill](skills/comic-iris-cut/SKILL.md)

示例按自选预测顺序展示 ZywOo、donk、m0NESY、KSCERATO 和 molodoy。输出 1080 × 1440，30 fps，10.53 秒。

## 快速开始

在 Windows 和 Python 3.12 上测试。画稿、地球纹理与合成配乐代码已包含在仓库里，复现无需图像生成服务。

```powershell
git clone https://github.com/father-6667777/comic-iris-cut.git
cd comic-iris-cut
python -m pip install -r requirements.txt
python -B v4/film.py --output final.mp4 --silent-copy
python -B v4/check_motion.py final.mp4
```

默认使用 Windows 的 Arial Black、Consolas Bold 和微软雅黑粗体。可将环境变量 IRIS_FONT_ARIBLK、IRIS_FONT_CONSOLAB、IRIS_FONT_MSYHBD 分别设为本地字体文件路径。最后一种字体需要支持中文。预览可加 --width 540，自带音乐可通过 --audio music.wav 替换。

## 使用 Codex

将 skills/comic-iris-cut 整个目录复制到 ~/.codex/skills/ 后打开新会话。在工程目录中试试以下请求。

> 使用 $comic-iris-cut 生成一个半分辨率预览，核对第 5 秒跨镜眨眼，再输出正式版和静音版。

[换人和眼睑标定步骤](skills/comic-iris-cut/SKILL.md) · [肖像绘制提示词](comic-review/prompts.md)

## 许可与素材

[MIT](LICENSE) 适用于本项目的代码与 Skill。示例画稿、视频、人物形象、队徽及第三方素材不在这份许可内。画稿由 ImageGen 根据提供的照片绘制。重用媒体时请核对相关授权。地球贴图的制作人员与原始链接见[素材说明](assets/earth_sources.md)。参考作品与镜头观察记录在[画稿说明](comic-review/prompts.md)中。
