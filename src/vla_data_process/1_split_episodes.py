#!/usr/bin/env python3
"""批量分析完整视频，将抓取与放置拆成独立且元数据一致的 LeRobot episode。"""
from aloha_pipeline import main

if __name__ == '__main__':
    raise SystemExit(main('split'))
