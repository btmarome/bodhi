from .wrangler import Wrangler
from .classifier import Classifier
from .interpreter import Interpreter
from .crossnobis import Crossnobis
from .rsa import RSA
from .mds import MDS
from .erp import ERP

# Fold construction and the crossnobis generalization estimator. These lived as
# loose files in analysis_code/decoding/ and were imported by sys.path.append,
# which meant generalization_matrix.ipynb kept its own inline COPY of
# _matrix_fold_core and the two silently drifted apart. Importing them from the
# package removes the possibility.
#
# Exposed as submodules rather than re-exported names: the notebooks want
# `from mvEEG.matrix_folds import matrix_matched_folds, register_configs, ...`
# and pulling a dozen fold helpers into the top-level namespace would bury the
# five classes above.
from . import quartet_folds
from . import matrix_folds
from . import crossnobis_gen