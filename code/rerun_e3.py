"""Complete E3 after the overnight failure (one aborted request); same restart/restore
procedure as overnight.py, resuming from the runs already recorded."""
import overnight as o

if __name__ == "__main__":
    o.log("E3 rerun started")
    o.step("3_e3_rerun", o.e3)
    o.step("4_analysis_rerun", o.analysis)
    o.log("E3 rerun finished")
