class ActivationIndexError(Exception):
    pass


class CorruptIndexError(ActivationIndexError):
    pass


class IncompatibleIndexError(ActivationIndexError):
    pass


class ConcurrentWriterError(ActivationIndexError):
    pass


class InvalidActivationError(ActivationIndexError, ValueError):
    pass
