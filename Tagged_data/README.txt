The tagged data is organized in 2 format, you can use the one you prefer
NPY Format:
	Structure: ts (timestamp), x, y, w, h, class
	A JSON file is included with the following class numbering:
	{
    		"0": "drone",
    		"1": "uav",
    		"2": "bird",
    		"3": "fly",
   		"4": "noise"
	}

JSON Format:
	These files can be read using the provided Python script