import wave
import struct
import math

sample_rate = 44100
duration = 5 # seconds
frequency = 440.0

obj = wave.open('ref.wav','w')
obj.setnchannels(1) # mono
obj.setsampwidth(2)
obj.setframerate(sample_rate)

data = []
for i in range(int(sample_rate * duration)):
    value = int(32767.0*math.sin(frequency*math.pi*2*i/sample_rate))
    data.append(struct.pack('<h', value))
    
obj.writeframes(b''.join(data))
obj.close()
print("Created ref.wav")
