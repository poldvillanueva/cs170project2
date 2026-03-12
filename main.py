#use datasets small 112 and large 2

def main():  
    filename = input("Welcome to Leo's Feature Selection Algorithm. " 
                 "\nType in the name of the file to test: ") 
    
    algo = int(input("Type the number of the alorithm you want to run:\n" 
                        "1) Forward Selection\n"
                        "2) Backward Elimination\n"))

    file = open(filename, "r")
    data = []

    for line in file: 
        string_values = line.split() 
        row = []
        for val in string_values: 
            row.append(float(val))
        
        data.append(row)
    file.close()

    print(f"\n This dataset has {len(data[0]) - 1} features (not including the class attribute), with {len(data)} instances.")
    

    
if __name__ == "__main__": 
    main()