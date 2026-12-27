"""Start the locked runner with this project's probe loaded first.
engine imports the older model by prepending its parent, which has a homonymous probe.
"""
from pathlib import Path
import probe
assert Path(probe.__file__).resolve().parent==Path(__file__).resolve().parent
import holdouts_extract
if __name__=='__main__':
    holdouts_extract.causal()
    holdouts_extract.blocks()
