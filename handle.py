import numpy

class stimulation_function: #激活函数类
    class sigmoid: #sigmoid函数
        name = 'sigmoid'
        @staticmethod
        def sigma(x):
            return 1 / (1 + numpy.exp(-x))

        @staticmethod
        def der_sigma(x):
            s = 1 / (1 + numpy.exp(-x))
            return s * (1 - s)
            
    class relu: #ReLU函数
        name = 'ReLU'
        @staticmethod
        def sigma(x):
            return numpy.maximum(0, x)

        @staticmethod
        def der_sigma(x):
            return (x > 0).astype(float)
    
    class tanh: #tanh函数
        name = 'tanh'
        @staticmethod
        def sigma(x):
            return numpy.tanh(x)
        
        @staticmethod
        def der_sigma(x):
            return 1 - numpy.tanh(x) ** 2
    
    class linear: #线性函数
        name = 'linear'
        @staticmethod
        def sigma(x):
            return x
        
        @staticmethod
        def der_sigma(x):
            return numpy.ones_like(x)

class error_function: #误差函数类
    class MSE: #均方误差
        name = 'MSE'
        @staticmethod
        def error(predict, desire):
            return numpy.mean((desire - predict) ** 2)
    
        @staticmethod
        def der_error(predict, desire):
            return 2 * (predict - desire)
    
    class MAE: #平均绝对误差
        name = 'MAE'
        @staticmethod
        def error(predict, desire):
            return numpy.mean(numpy.abs(desire - predict))
        
        @staticmethod
        def der_error(predict, desire):
            return numpy.sign(predict - desire)