
# step3_see_autocast_mnist.py
# Experiment 7 - Demonstration of Automatic Mixed Precision

import torch
from lab_common_mnist import Net, IN_CH, train_x, device

model = Net(IN_CH).to(device)
model.eval()

print("Automatic Mixed Precision Demonstration")
print("---------------------------------------")

print("Model parameter dtype:",
      next(model.parameters()).dtype)

sample = train_x[:4]

with torch.no_grad():

    output_fp32 = model(sample)

    with torch.autocast("cuda", dtype=torch.float16):
        output_amp = model(sample)

print("Normal FP32 output dtype:", output_fp32.dtype)
print("AMP output dtype:", output_amp.dtype)
print("Output shape:", output_amp.shape)

print("\nAMP demonstration completed successfully.")
