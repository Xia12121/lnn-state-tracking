from .parity import generate_parity, ParityDataset
from .modular_counting import generate_modular_counting, ModularCountingDataset
from .dyck import generate_dyck1, Dyck1Dataset
from .mqar import generate_mqar, MQARDataset

# All synthetic state-tracking tasks are by default trained with PER-STEP
# supervision: at every position the model must predict the cumulative state
# (running parity / running sum mod m / "is the prefix valid Dyck-1"). This
# avoids the well-known trivial fixed point of last-timestep parity (output
# 0.5/0.5 → loss = ln 2) and gives much stronger gradient signal, while still
# being a genuine state-tracking task: the model must maintain a persistent
# state to keep getting the labels right at every step.
TASKS = {
    "parity": {
        "input_size": 1,
        "num_classes": 2,
        "is_seq_label": True,
    },
    "mod3": {
        "input_size": 1,
        "num_classes": 3,
        "is_seq_label": True,
    },
    "mod5": {
        "input_size": 1,
        "num_classes": 5,
        "is_seq_label": True,
    },
    "dyck1": {
        "input_size": 1,
        "num_classes": 2,
        "is_seq_label": True,
    },
    "mqar": {
        "input_size": None,        # set from embedding dim
        "num_classes": None,       # set from vocab_size
        "is_seq_label": True,
    },
}
