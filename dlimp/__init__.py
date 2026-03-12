
import tensorflow as tf

class DLataset:
    """A dummy DLataset for inference/evaluation purposes without full dlimp install."""
    def __init__(self, dataset=None):
        self.dataset = dataset
        self.element_spec = getattr(dataset, 'element_spec', None) if dataset else None

    @classmethod
    def from_rlds(cls, builder, *args, **kwargs):
        # Return a dummy dataset - this path should ideally be skipped during inference
        print("WARNING: Using Dummy DLataset from_rlds")
        return cls()

    def with_ram_budget(self, *args, **kwargs):
        return self

    def ignore_errors(self, *args, **kwargs):
        return self
    
    def map(self, *args, **kwargs):
        return self
        
    def filter(self, *args, **kwargs):
        return self

    def batch(self, *args, **kwargs):
        return self

    def repeat(self, *args, **kwargs):
        return self

    def shuffle(self, *args, **kwargs):
        return self

    def prefetch(self, *args, **kwargs):
        return self

    def apply(self, *args, **kwargs):
        return self
    
    def flatten(self, *args, **kwargs):
        return self

# Dummy helper functions
def read_resize_image(*args, **kwargs):
    return tf.zeros((224, 224, 3), dtype=tf.uint8)

def resize_image(*args, **kwargs):
    return tf.zeros((224, 224, 3), dtype=tf.uint8)

def augment_image(*args, **kwargs):
    return tf.zeros((224, 224, 3), dtype=tf.uint8)
