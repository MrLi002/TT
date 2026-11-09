import argparse
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--height', type=int, required=True)
    p.add_argument('--width', type=int, required=True)
    p.add_argument('--stride', type=int, default=4)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--bytes', type=int, choices=[2, 4], default=4)
    a = p.parse_args()
    h, w = -(-a.height//a.stride), -(-a.width//a.stride)
    n = h*w
    full = a.batch*n*n*a.bytes*sum(1/4**i for i in range(4))/1e9
    print(f'padded grid={h}x{w}; four-level all-pairs correlation only: approximately {full:.3f} GB')
    print('Excludes encoder/update activations, gradients, optimizer, tracker, synthesis, and other target/direction calls.')
