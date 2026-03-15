#use datasets small 112 and large 2
import math
import time


def leave_one_out_cross_validation(data, current_set, feature_to_add): 
    features = list(current_set)
    if feature_to_add != None: 
        features.append(feature_to_add)
    
    number_correctly_classified = 0

    for i in range(len(data)): 
        object_to_classify = [data[i][feature] for feature in features]
        label_object_to_classify  = data[i][0]

        nearest_neighbor_distance = float('inf')
        nearest_neighbor_location = float('inf')
        for k in range(len(data)): 
            if k != i:
                neighbor = [data[k][feature] for feature in features]
                distance = math.dist(object_to_classify, neighbor)
                if distance < nearest_neighbor_distance:
                    nearest_neighbor_distance = distance
                    nearest_neighbor_location = k
                    nearest_neighbor_label = data[nearest_neighbor_location][0]

        if label_object_to_classify == nearest_neighbor_label: 
            number_correctly_classified += 1

    accuracy = (number_correctly_classified / len(data)) 
    return accuracy

def forward_selection(data): 
    start_time = time.time()
    all_features = list(range(1, len(data[0])))
    beginning_accuracy = leave_one_out_cross_validation(data, all_features, None)
    print(f'Running nearest neighbor with all {len(data[0]) - 1} features, using "leaving-one-out" evaluation, I get an accuracy of {round(beginning_accuracy * 100, 1)}%.')
    print('\nBeginning Search!')

    current_set = []
    best_overall_accuracy = 0
    best_overall_set = []
    warning = False
    # consecutive_decrease = 0

    for i in range(1, len(data[0])): 
        print(f'\nOn the {i}th level of the search tree')
        feature_to_add_at_this_level = None
        best_so_far_accuracy = 0

        for k in range(1, len(data[0])): 
            if k not in current_set: 
                accuracy = leave_one_out_cross_validation(data, current_set, k)
                features_to_test = set(current_set + [k])
                print(f'    Using feature(s) {features_to_test} accuracy is {round(accuracy * 100, 1)}%')

                if accuracy > best_so_far_accuracy:
                    best_so_far_accuracy = accuracy
                    feature_to_add_at_this_level = k

        current_set.append(feature_to_add_at_this_level)

        if best_so_far_accuracy > best_overall_accuracy:
            best_overall_accuracy = best_so_far_accuracy
            best_overall_set = list(current_set)
            # consecutive_decrease = 0
        elif not warning: 
            print(f'\n(Warning, Accuracy has decreased! Continue search in case of local maxima)')
            warning = True
            # consecutive_decrease += 1
            # if consecutive_decrease >= 5: 
            #     break

        print(f'\nFeature set {set(current_set)} was best, accuracy is {round(best_so_far_accuracy * 100, 1)}%.')
    print(f'\nFinished search. The best feature subset is {set(best_overall_set)}, which has an accuracy of {round(best_overall_accuracy * 100, 1)}%.')
    
    total_time = round(time.time() - start_time, 1)
    print(f'\nTotal search time: {total_time} seconds.')

def backward_elimination(data): 
    start_time = time.time()
    all_features = list(range(1, len(data[0])))
    beginning_accuracy = leave_one_out_cross_validation(data, all_features, None)
    print(f'Running nearest neighbor with all {len(data[0]) - 1} features, using "leaving-one-out" evaluation, I get an accuracy of {round(beginning_accuracy * 100, 1)}%.')
    print('\nBeginning Search!')

    current_set = list(all_features)
    best_overall_accuracy = beginning_accuracy
    best_overall_set = list(current_set)
    warning = False
    # consecutive_decrease = 0

    for i in range(1, len(all_features)): 
        print(f'\nOn the {i}th level of the search tree')
        feature_to_remove_at_this_level = None
        best_so_far_accuracy = 0

        for k in current_set: 
            features_to_test = list(current_set)
            features_to_test.remove(k)
            accuracy = leave_one_out_cross_validation(data, features_to_test, None)
            print(f'    Using feature(s) {features_to_test} accuracy is {round(accuracy * 100, 1)}%')

            if accuracy > best_so_far_accuracy:
                best_so_far_accuracy = accuracy
                feature_to_remove_at_this_level = k

        current_set.remove(feature_to_remove_at_this_level)

        if best_so_far_accuracy > best_overall_accuracy:
            best_overall_accuracy = best_so_far_accuracy
            best_overall_set = list(current_set)
            # consecutive_decrease = 0
        elif not warning: 
            print(f'\n(Warning, Accuracy has decreased! Continue search in case of local maxima)')
            warning = True
            # consecutive_decrease += 1
            # if consecutive_decrease >= 5: 
            #     break

        print(f'\nFeature set {set(current_set)} was best, accuracy is {round(best_so_far_accuracy * 100, 1)}%.')
    print(f'\nFinished search. The best feature subset is {set(best_overall_set)}, which has an accuracy of {round(best_overall_accuracy * 100, 1)}%.')

    total_time = round(time.time() - start_time, 1)
    print(f'\nTotal search time: {total_time} seconds.')

def load(filename): 
    file = open(filename, 'r')
    data = []

    for line in file: 
        string_values = line.split() 
        row = []
        for val in string_values: 
            row.append(float(val))
        data.append(row)
    file.close()

    print(f'\nThis dataset has {len(data[0]) - 1} features (not including the class attribute), with {len(data)} instances.')
    return data

def main():  
    filename = input("Welcome to Leo's Feature Selection Algorithm. " 
                 '\nType in the name of the file to test: ') 
    
    algo = int(input('Type the number of the alorithm you want to run:\n' 
                        '1) Forward Selection\n'
                        '2) Backward Elimination\n'))
    data = load(filename)
    if algo == 1: 
        forward_selection(data)
    elif algo == 2: 
        backward_elimination(data)

    
if __name__ == '__main__': 
    main()