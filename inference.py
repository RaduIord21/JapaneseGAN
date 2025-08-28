import torch


def generate(generator, latent_dim,device, no_of_samples=100):
    z = torch.randn(no_of_samples, latent_dim).to(device)
    generated_img = generator(z.view(z.size(0), z.size(1), 1, 1))
    generated_img = generated_img.view(no_of_samples, 1, 64, 64).cpu().detach()
    return generated_img
