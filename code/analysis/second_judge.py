"""The second judge's report, from its saved label for each reply."""
import os, sys, common
os.environ["J2_OUT"] = str(common.DATA / "second_judge"); sys.path.insert(0, str(common.ROOT / "code/judge2")); import judge2
if __name__ == "__main__": judge2.report()
