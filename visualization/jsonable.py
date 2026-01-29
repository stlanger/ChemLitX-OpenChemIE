import json
import numpy as np

class Jsonable:

    def __init__(self):
        pass

    def to_jsonable(self, x, indent=4):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, dict):
            return {k: self.to_jsonable(v) for k, v in x.items()}
        if isinstance(x, list):
            return [self.to_jsonable(v) for v in x]
        
        return x

    
    def dump_json_file(self, filepath, x, indent=4):
        with open(filepath, "w", encoding="utf-8") as f:
             json.dump(self.to_jsonable(x), f, indent=indent)