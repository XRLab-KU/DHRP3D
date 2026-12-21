"""Loading a checkpoint into a model that keeps only a part of it."""


def load_weights(model, state, unused):
    """Every parameter of model must be in state, and what is left in state must be a removed part: unused(key) true."""
    missing, extra = model.load_state_dict({k: v for k, v in state.items() if not unused(k)}, strict=False)
    if missing or extra:
        raise RuntimeError(f'{type(model).__name__}: the checkpoint does not match, missing {missing[:5]}, unexpected {extra[:5]}')
