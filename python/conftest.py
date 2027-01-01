"""确保在任意目录运行 pytest 时都能导入 python/ 下的 rlcourse 和 lessons。"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
