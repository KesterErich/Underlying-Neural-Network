import random
import numpy

import opera

def check():
    i = random.random()
    return i, numpy.sin(i)

def main():
    '''
    layer_description = [
            {
            'layer_type': 'i', 'layer_name': 'input', 
            'input_size': 1
            },
            {
            'layer_type': 'h', 'layer_name': 'hidden_1', 
            'input_size': 1, 'output_size': 50, 
            'stim_fuc': 'sigmoid', 
            'weight': None, 'bias': None, 
            'learning_rate': 0.01
            },
            {
            'layer_type': 'h', 'layer_name': 'hidden_2', 
            'input_size': 50, 'output_size': 100, 
            'stim_fuc': 'sigmoid', 
            'weight': None, 'bias': None, 
            'learning_rate': 0.01
            },
            {
            'layer_type': 'h', 'layer_name': 'hidden_3', 
            'input_size': 100, 'output_size': 100, 
            'stim_fuc': 'sigmoid', 
            'weight': None, 'bias': None, 
            'learning_rate': 0.01
            },
            {
            'layer_type': 'h', 'layer_name': 'hidden_4', 
            'input_size': 100, 'output_size': 50, 
            'stim_fuc': 'sigmoid', 
            'weight': None, 'bias': None, 
            'learning_rate': 0.01
            },
            {
            'layer_type': 'o', 'layer_name': 'output', 
            'input_size': 50, 'output_size': 1, 
            'stim_fuc': 'sigmoid', 'error_fuc': 'MSE', 
            'weight': None, 'bias': None, 
            'learning_rate': 0.01
            }
           ]
    '''
    layer_description = numpy.load('parameters.npy', allow_pickle=True).tolist()
    nn = opera.nn_operation(layer_description)
    state = True
    while state:
        command = input(">>>")
        if command == 'train':
            nn.train(10000, check)
        elif command == 'test':
            for _ in range(10):
                y_pred = nn.test(10, check)
                print(y_pred)
        elif command == 'use':
            x = float(input("input a number: "))
            y_pred = nn.use_model(x)
            print(f"predicted output: {y_pred}")
        elif command == 'exit':
            state = False

if __name__ == '__main__':
    main()