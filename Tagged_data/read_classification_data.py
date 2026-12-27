# The json data is build in the folowing way:
# data : the json data
# class label : data['annotations']['label']
# frame_number : data['annotations']['metadata']['system']['snapshots_']['frame']
# list of coordinate of the bounding box [{'x': x1, 'y': y1}, {'x': x2, 'y':y2}] : data['annotations']['metadata']['system']['snapshots_']['data']



# This script reads data from a JSON file and converts it into a dictionary.
# The dictionary uses the frame number as the key and the label as a subkey.
# Dictionary['frame_number']['object_label'] = [[x1, y1, w1, h1], [x2, y2, w2, h2], ...]
# Feel free to modify the dictionary structure to suit your needs.
import json
from collections import defaultdict

JSON_FILE_NAME = r"C:\Users\e047991\Downloads\camera0_240716_191003 (1).json"
with open(JSON_FILE_NAME, 'r') as file:
    data = json.load(file)

new_dict = defaultdict(lambda: defaultdict(list))
for annotation in data['annotations']:
    label = annotation['label']
    for value in annotation['metadata']['system']['snapshots_']:
        if value['objectVisible']:
            frame = value['frame']
            coords = [value['data'][0]['x'], value['data'][0]['y'], value['data'][1]['x']-value['data'][0]['x'], value['data'][1]['y']-value['data'][0]['y']]
            new_dict[frame][label].append(coords)

# Convert defaultdict to regular dict for final output
new_dict = {frame: dict(labels) for frame, labels in new_dict.items()}
print(new_dict)



