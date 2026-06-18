import torch

matrix = torch.tensor([[1, 2, 3], 
                        [4, 5, 6], 
                        [7, 8, 9]], dtype=torch.float)

# create boolean mask for the upper triangle (excluding diagonal)
upper_mask = torch.triu(torch.ones_like(matrix), diagonal=1)
print(upper_mask)
upper_mask_bool = upper_mask.bool()
print(upper_mask_bool)

# fill the uper triangle positions with -inf, leave the rest unchanged
masked_matrix = matrix.masked_fill(upper_mask_bool, float('-inf'))
print(masked_matrix)
