# Lesta《Мир кораблей》正式更新公告 → 完整图片 PDF

默认仅抓取 `https://korabli.su/ru/news/game-updates/` 分类中的正式更新公告，不抓公共测试、促销或其他游戏的新闻。直接使用官网新闻列表分页接口发现网址，不拼接或猜测版本号。

## 使用

支持 macOS / Linux，依赖 `uv`、`curl` 和 Chromium。macOS 安装了 Google Chrome 时会自动使用它的独立临时配置，不读取个人浏览记录或登录信息。

在 macOS 上可以双击本目录的 `run.command`。也可以从任意目录运行：

```sh
./run.command
```

首次运行下载最新一篇正式更新公告，保存追踪起点；以后每次运行检查从该起点以来的公告，只保存未成功归档或 PDF 已丢失/被修改的文章。因此两次运行之间跨过多个版本也不会只保存最新的一篇。已失败的正式公告也会重试。没有新文章时直接退出。

输出默认位于仓库根目录 `output/lesta-news/`，不依赖当前工作目录。每篇保存：

- `.pdf`：白底打印版，图片保持完整比例、图库逐张展开。
- `.html`：图片已内嵌的离线版，便于另行打印。
- `.json`：来源、页数、图片清单和校验值。
- `manifest.json`：成功/失败记录及追踪起点；不要删除，否则会重新初始化。

常用参数（在本目录执行）：

```sh
# 仅列出最近 12 篇正式公告
./run.command --list 12

# 补存最近 12 篇正式公告；重复运行会跳过已保存项
./run.command --backfill 12

# 保存指定文章，包括明确指定的公共测试公告
./run.command --url 'https://korabli.su/ru/news/public-test/public-test-2611/'

# 改变输出目录（每个目录维护独立历史）
./run.command --output "$HOME/Documents/Lesta新闻"

# 官网修改了已保存文章时，重新导出最近 2 篇
./run.command --backfill 2 --force
```

`--backfill N` 按官网发布时间选取最近 N 篇，保留原有追踪起点。尚未执行过普通运行时，补存不会建立追踪起点；下次普通运行以当时最新公告开始追踪。`--url` 也不改变追踪起点。

若无 Google Chrome，安装 Playwright 配套 Chromium 后运行：

```sh
uv run --script archive.py --help
uv run --with playwright python -m playwright install chromium
./run.command --browser chromium
```

也可以使用独立虚拟环境，安装 `requirements.txt` 后执行 `python archive.py`。Linux 如缺少浏览器系统依赖，按 Playwright 官方安装说明安装依赖。首次 `uv` 运行会自动安装本脚本声明的 Python 依赖，不修改主项目依赖。

## 图片完整性与失败处理

脚本加载官网真实页面，等待内容组件挂载并滚动触发延迟加载。然后生成独立的静态打印文档：

1. 展开各个标签页、折叠内容、横向图库。
2. 将图库和正文背景图片转换为真正的图片，优先使用页面源代码明确提供的原图网址。
3. 将源代码中存在但动态页面未挂载的图片补到末尾的“Дополнительные изображения”部分。
4. 并发下载并缓存图片，全部内嵌后逐张验证浏览器能够解码。
5. 生成 PDF，验证可读正文，再原子替换目标 PDF、写入成功记录。

不把图片下载失败视为成功，不关闭 TLS 证书校验。失败时退出码为 `1`，控制台显示失败的网址，下次普通运行重试已知失败的正式公告。列表读取失败或分页上限不足也会报错，不会假装“没有新文章”。使用进程锁避免两个任务同时修改同一输出目录。

官网活动日历条的 `::before` 纹理属于重复装饰，会省略；日历文字与链接保留。图片、正文和表格保留，网页动画、视频、交互、原站主题样式不可能原样装入 PDF；视频保留可用链接。网站大幅调整结构时，脚本可能需要更新。网页通过 JavaScript 尚未加载成功的非图片内容不保证能恢复；这不等同于官网提供的官方 PDF。

默认不会定时运行，也没有安装后台任务。需要定时运行时，让你的任务调度器调用 `run.command` 即可，成功退出码为 `0`。运行电脑必须开机并联网。

## 验证

```sh
uv run --with beautifulsoup4 --with playwright --with pypdf --with pillow \
  python -m unittest discover -s . -p 'test_*.py' -v
```

离线测试覆盖官网分页、文章范围、原图映射、缺图报错和损坏 PDF 的重试。实际 PDF 还应抽查图片与表格分页；导出过程的自动校验不能替代所有视觉检查。
