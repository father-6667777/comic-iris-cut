# CS2 五人美漫剪辑 · 第四版

[播放成片](../CS2-TOP5-v4.mp4)　[静音版](../CS2-TOP5-v4-silent.mp4)　[分镜图](../CS2-frames-v4.jpg)

成片采用 3∶4 竖屏，1080 × 1440，30 fps，共 316 帧。选手名次按指定顺序显示，片中标为预测。配乐采用原创电子乐，合成时调低 3.5 dB，为压缩编码留出余量。

## 镜头设计

- 开头保留地球缩成黑点的镜头。黑点成为 ZywOo 的瞳孔，接着出现铅笔线、墨色和金色虹膜。
- 第 61 帧起按 ZywOo、donk、m0NESY、KSCERATO、molodoy 的顺序展示半脸，每人 15 帧。
- 第 148–154 帧由 ZywOo 闭眼、donk 睁眼，之后推近至单眼，切换逐步加快到每 6–8 帧一次。
- 第 291 帧回到 ZywOo，按双眼间距匹配画稿和全身图，快速拉远。

画面中的右侧瞳孔由摄影机跟随。双眼分别使用球面投影计算虹膜方向、眼睑遮挡和角膜高光。脚本按画稿中每只眼的轮廓计算闭眼轨迹。画面焦点随整段镜头缓慢移动，在换人时保持连贯。

## 复现

在项目根目录运行以下命令。使用原工程的 Python 环境、Windows 字体和根目录素材。第一行会重新生成两个第四版文件，第二行只读取成片。

```powershell
python -B v4/film.py --silent-copy
python -B v4/check_motion.py CS2-TOP5-v4.mp4
```

[镜头和切点](motion.py) · [眼球和眼睑](eyes.py) · [十只眼睛的轮廓](eyelids.json) · [摄影、合成和导出](film.py)

本次导出后对 226 帧睁眼画面进行了测量，按黑瞳边界拟合的中心与目标轨迹之间的中位误差为 1.07 像素。睁眼切换前后两帧的最大中心位移为 3.57 像素。第 151 帧眼睑完全合拢。配乐版和静音版的 H.264 视频流哈希相同。

## 画稿来源

使用[五张已确认的正脸画稿](../comic-review/preview.png)，保留[原始绘制提示词](../comic-review/prompts.md)。[结尾全身稿](ZywOo-full-ink.png)使用内置 ImageGen 绘制。依次输入已确认的 ZywOo 美漫头像、站姿参考图和用户补发的 ZywOo 正脸照。

### 全身稿提示词

Outpaint the man from image 1 into a single full-body vertical 3:4 illustration for the final shot of a contemporary American graphic novel. Image 1 is the absolute reference for his face, eyeglasses, clothing collar, curls, expression, lighting on the face, and black-ink style. EXACTLY the same young man ZywOo. Keep his face completely frontal and almost symmetrical, chin subtly lifted looking straight at us with restrained confidence, hair parted in dark waves like image 1, rectangular eyeglasses, chin beard, soft cheeks, cheek mole. The face has the same medium dark gray planes, tapered ink hatch lines, white eye whites and jewel yellow gold irises with round black pupils and tiny white highlights.
Image 2 is a pose and jersey reference ONLY. Keep the centered relaxed upright front stance of image 2, substantial natural build, weight evenly on two feet, both hands in pockets, straight dark pants and sneakers. Keep a dark Vitality esports jersey with a pale gray angular double chevron across the chest and small bee insignia. Image 3 shows the original subject and real glasses for identity reference. His collar is as in image 1. His face and glasses must match image 1, including the angle. Draw him from crown to soles with shoes on the ground. Stand tall filling 91% of image height, hair 4% from the top, shoes 5% from the bottom. Front-on normal lens. The face stays centered, not turned to the side.
Everything is entirely neutral grayscale EXCEPT for the tiny brilliant gold irises. A dark charcoal arena backdrop fading to near-black, a single overhead white shaft of smoky light just behind the player, fine monochrome stippling and ink screen print, understated vignette, thin silvery rim highlights on the outlines of his hair, shoulders, arms and shoes, inky black cast shadow on the floor. Black ink with bold graphic silhouettes, painterly greys and a few crisp parallel hatch marks, hard graphic planes like image 1. No other people or panels, no title, no legible text, no watermark, no borders, no reflections hiding the eyes, no photorealism. Full-body hero portrait, one final master artwork.
