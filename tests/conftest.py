# Configure determinism (CUBLAS workspace, no TF32) before any test touches CUDA.
from alca.utils import configure_determinism

configure_determinism()
