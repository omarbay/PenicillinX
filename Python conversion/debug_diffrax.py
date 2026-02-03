
import jax
import jax.numpy as jnp
import diffrax

def test_diffrax_basic():
    def vector_field(t, y, args):
        return -y

    term = diffrax.ODETerm(vector_field)
    solver = diffrax.Dopri5()
    t0 = 0.0
    t1 = 1.0
    y0 = jnp.array([1.0])
    dt0 = 0.1
    
    sol = diffrax.diffeqsolve(
        term, solver, t0=t0, t1=t1, dt0=dt0, y0=y0
    )
    print("Success:", sol.ys)

if __name__ == "__main__":
    test_diffrax_basic()
