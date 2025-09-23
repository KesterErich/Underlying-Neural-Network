import numpy

import layer
import handle

class nueron_network:
    def __init__(self, layer_description):
        self.trained = False
        self.layers = [] #初始化全连接层
        for i in layer_description: #导入模型
            if i['layer_type'] == 'i':
                self.layers.append(
                    layer.input_layer(
                        i['layer_name'],
                        i['input_size']
                        )
                    )
            elif i['layer_type'] == 'h':
                try:
                    learning_rate = i['learning_rate']
                except:
                    learning_rate = 0.01
                self.layers.append(
                    layer.hidden_layer(
                        i['layer_name'],
                        i['input_size'], 
                        i['output_size'], 
                        getattr(handle.stimulation_function, i['stim_fuc']), 
                        w = i['weight'], 
                        b = i['bias'], 
                        learning_rate = learning_rate
                        )
                    )
            elif i['layer_type'] == 'o':
                try:
                    learning_rate = i['learning_rate']
                except:
                    learning_rate = 0.01
                self.layers.append(
                    layer.output_layer(
                        i['layer_name'],
                        i['input_size'], 
                        i['output_size'], 
                        getattr(handle.stimulation_function, i['stim_fuc']), 
                        getattr(handle.error_function, i['error_fuc']), 
                        w = i['weight'], 
                        b = i['bias'], 
                        learning_rate = learning_rate
                        )
                    )
            else:
                raise Exception("layer type error")
            
    def forward(self, input): #正向传播
        result = input
        for i in self.layers:
            result = i.forward(result)
        return result
    
    def backward(self, desire): #反向传播
        error_on_front = None
        for i in reversed(self.layers):
            if i.layer_type == 'i':
                pass
            elif i.layer_type == 'o':
                error_on_front = i.backward(desire)
            elif i.layer_type == 'h':
                error_on_front = i.backward(error_on_front)
            else:
                raise Exception("layer type error")

class nn_operation:
    def __init__(self, layer_description):
        ''' model structure example:
        layer_description = [
            {
            'layer_type': 'i', 'layer_name': 'input', 
            'input_size': 1
            },
            {
            'layer_type': 'h', 'layer_name': 'hidden_1', 
            'input_size': 1, 'output_size': 100, 
            'stim_fuc': 'sigmoid', 
            'weight': None, 'bias': None, 
            'learning_rate': 0.01
            },
            {
            'layer_type': 'h', 'layer_name': 'hidden_2', 
            'input_size': 100, 'output_size': 100, 
            'stim_fuc': 'sigmoid', 
            'weight': None, 'bias': None, 
            'learning_rate': 0.01
            },
            {
            'layer_type': 'o', 'layer_name': 'output', 
            'input_size': 100, 'output_size': 1, 
            'stim_fuc': 'sigmoid', 'error_fuc': 'MSE', 
            'weight': None, 'bias': None, 
            'learning_rate': 0.01
            }
           ]
        '''
        self.nn = nueron_network(layer_description)
    
    def train(self, time, check_fuc): #训练模型
        self.nn.trained = True
        last_error = None
        for i in range(time):
            input, desire = check_fuc()
            self.nn.forward(input)
            self.nn.backward(desire)
            error = self.nn.layers[-1].loss
            print('epoch:' + str(i) + ' input:' + str(input) + ' output:' + str(self.nn.layers[-1].last_output) +" desire:" + str(desire) + " error:" + str(error))
            if error < 0.000001:
                if last_error == None:
                    self.save('parameters.npy')
                    last_error = error
                else:
                    if error < last_error:
                        self.save('parameters.npy')
                        last_error = error
    
    def test(self, test_time, check_fuc): #测试模型
        if self.nn.trained == True:
            for i in range(test_time):
                input, desire = check_fuc()
                output = self.nn.forward(input)
                error = self.nn.layers[-1].loss
                return 'test:' + str(i) + ' output:' + str(output) +" desire:" + str(desire) + " error:" + str(error)
        else:
            raise Exception("Model was not trained already!")
    
    def use_model(self, input): #使用模型进行输出
        if self.nn.trained == True:
            output = self.nn.forward(input)
            return output
        else:
            raise Exception("Model was not trained already!")
    
    def save(self, path): #保存模型参数
        if self.nn.trained == True:
            parameters = []
            for i in self.nn.layers:
                if i.layer_type == 'i':
                    input_layer_description = {
                        'layer_type': i.layer_type,
                        'layer_name': i.layer_name,
                        'input_size': i.input_size
                    }
                    parameters.append(input_layer_description)
                elif i.layer_type == 'h':
                    description = {
                        'layer_type': i.layer_type,
                        'layer_name': i.layer_name,
                        'input_size': i.input_size,
                        'output_size': i.output_size,
                        'stim_fuc': i.stim_fuc.name,
                        'weight': i.w,
                        'bias': i.b, 
                        'learning_rate': i.learning_rate
                    }
                    parameters.append(description)
                elif i.layer_type == 'o':
                    description = {
                        'layer_type': i.layer_type,
                        'layer_name': i.layer_name,
                        'input_size': i.input_size,
                        'output_size': i.output_size,
                        'stim_fuc': i.stim_fuc.name,
                        'error_fuc': i.error_fuc.name,
                        'weight': i.w,
                        'bias': i.b, 
                        'learning_rate': i.learning_rate
                    }
                    parameters.append(description)
                else:
                    raise Exception("layer type error")
            numpy.save(path, parameters)
        else:
            raise Exception("Model was not trained already!")