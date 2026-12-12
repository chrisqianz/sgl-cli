"""终端 UI：组件、样式、键位与多窗口看板。

刻意不做顶层 re-export：看板组件依赖 rich 且体积不小，按需 ``from sgl_cli.ui.xxx import yyy``
导入可以让 ``sgl-cli start`` 这类纯 CLI 路径不必加载渲染层。
"""
