import numpy

class input_layer:
    def __init__(self, layer_name, input_size):
        self.input_size = input_size
        self.last_output = None
        self.layer_type = 'i'
        self.layer_name = layer_name
    
    def forward(self, input):
        input = numpy.atleast_2d(input)
        self.last_output = input
        return self.last_output



class hidden_layer:
    def __init__(self, layer_name, input_size, output_size, stim_fuc, w = None, b = None, learning_rate = 0.01):
        if w is None: #初始化该层权重
            self.w = numpy.random.randn(input_size, output_size)
        else:
            self.w = w
        if b is None: #初始化该层偏置
            self.b = numpy.random.randn(output_size)
        else:
            self.b = b
        #存储该层基本参数
        self.input_size = input_size
        self.output_size = output_size
        self.stim_fuc = stim_fuc
        self.learning_rate = learning_rate
        #存储该层其他计算项
        self.last_input = None
        self.last_output = None
        self.z = None
        self.layer_type = 'h'
        self.layer_name = layer_name

    def forward(self, input):
        #存入输出
        input = numpy.atleast_2d(input)
        self.last_input = input
        #计算z
        self.z = numpy.dot(input, self.w) + self.b
        #返回输出
        self.last_output = self.stim_fuc.sigma(self.z)
        return self.last_output
    
    def backward(self, error_on_front):
        #误差项
        delta = error_on_front * self.stim_fuc.der_sigma(self.z)  # (batch, out)
        #计算权重和偏置的梯度
        d_w = numpy.dot(self.last_input.T, delta)  # (in, out)
        d_b = numpy.sum(delta, axis=0)  # (out,)
        #更新权重和偏置
        self.w -= self.learning_rate * d_w
        self.b -= self.learning_rate * d_b
        #返回对前一层的误差
        return numpy.dot(delta, self.w.T)



class output_layer:
    def __init__(self, layer_name, input_size, output_size, stim_fuc, error_fuc, w = None, b = None, learning_rate = 0.01):
        if w is None: #初始化该层权重
            self.w = numpy.random.randn(input_size, output_size)
        else:
            self.w = w
        if b is None: #初始化该层偏置
            self.b = numpy.random.randn(output_size)
        else:
            self.b = b
        #存储该层基本参数
        self.input_size = input_size
        self.output_size = output_size
        self.stim_fuc = stim_fuc
        self.error_fuc = error_fuc
        self.learning_rate = learning_rate
        #存储该层其他计算项
        self.last_input = None
        self.last_output = None
        self.z = None
        self.layer_type = 'o'
        self.loss = None
        self.layer_name = layer_name
    
    def forward(self, input):
        #存入输出
        input = numpy.atleast_2d(input)
        self.last_input = input
        #计算z
        self.z = numpy.dot(input, self.w) + self.b
        #返回输出
        self.last_output = self.stim_fuc.sigma(self.z)
        return self.last_output
    
    def backward(self, desire):
        #计算损失
        self.loss = self.error_fuc.error(self.last_output, desire)
        #计算损失对输出的梯度
        d_loss_output = self.error_fuc.der_error(self.last_output, desire)  # (batch, out)
        #计算输出对z的梯度
        d_output_z = self.stim_fuc.der_sigma(self.z)  # (batch, out)
        #误差项
        delta = d_loss_output * d_output_z  # (batch, out)
        #计算权重和偏置的梯度
        d_w = numpy.dot(self.last_input.T, delta)  # (in, out)
        d_b = numpy.sum(delta, axis=0)  # (out,)
        #更新权重和偏置
        self.w -= self.learning_rate * d_w
        self.b -= self.learning_rate * d_b
        #返回对前一层的误差
        return numpy.dot(delta, self.w.T)