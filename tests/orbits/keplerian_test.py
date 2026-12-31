import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import pytest

from jaxoplanet import constants
from jaxoplanet.orbits.keplerian import Body, Central, System
from jaxoplanet.test_utils import assert_allclose, assert_pytree_allclose


@pytest.fixture(
    params=[
        {
            "central": Central(mass=1.3, radius=1.1),
            "bodies": [
                Body(
                    mass=0.1,
                    time_transit=0.1,
                    period=12.5,
                    inclination=0.3,
                )
            ],
        },
        {
            "central": Central(mass=1.3, radius=1.1),
            "bodies": [
                Body(
                    mass=0.1,
                    time_transit=0.1,
                    period=12.5,
                    inclination=0.3,
                    eccentricity=0.3,
                    omega_peri=-1.5,
                    asc_node=0.3,
                )
            ],
        },
        {
            "central": Central(mass=1.3, radius=1.1),
            "bodies": [
                Body(
                    mass=0.1,
                    time_transit=0.1,
                    period=12.5,
                    inclination=0.3,
                    eccentricity=0.3,
                    omega_peri=-1.5,
                    asc_node=0.3,
                    parallax=25e-3,
                )
            ],
        },
        {
            "central": Central(mass=1.3, radius=1.1),
            "bodies": [
                Body(
                    radial_velocity_semiamplitude=10 * constants.m_per_s,
                    time_transit=0.1,
                    period=12.5,
                    inclination=0.3,
                    eccentricity=0.3,
                    omega_peri=-1.5,
                    asc_node=0.3,
                    parallax=25e-3,
                )
            ],
        },
    ]
)
def system(request):
    return System(**request.param)


@pytest.fixture
def time():
    return jnp.linspace(-50.0, 50.0, 500)


def test_keplerian_central_density():
    star = Central()

    # ((1 * u.Msun / u.Rsun**3).to(u.g / u.cm**3)).value
    conversion = 5.905271918964842

    assert_allclose(star.density * conversion, 1.4, atol=0.01)


def test_keplerian_central_from_orbit():
    sun = Central.from_orbital_properties(
        period=365.25,
        semimajor=constants.au,
        radius=1.0,
        body_mass=constants.M_earth,
    )

    # add large tolerance to account for lack of precision in ureg.yr
    assert_allclose(sun.mass, 1.0, atol=5e-5)


def test_keplerian_body_keplers_law():
    orbit = System().add_body(
        semimajor=constants.au,
    )
    assert_allclose(orbit.bodies[0].period, 365.25, atol=0.01)

    orbit = System().add_body(period=365.25)
    assert_allclose(orbit.bodies[0].semimajor, constants.au, atol=0.01)


@pytest.mark.parametrize("prefix", ["", "central_", "relative_"])
def test_keplerian_body_velocity(time, system, prefix):
    body = system.bodies[0]
    if body.radial_velocity_semiamplitude is not None:
        pytest.skip(
            "velocity will not be the derivative of position when "
            "radial_velocity_semiamplitude is set"
        )
    v = getattr(body, f"{prefix}velocity")(time)
    for i, v_ in enumerate(v):
        pos_func = getattr(body, f"{prefix}position")
        assert_allclose(
            v_,
            jax.vmap(jax.grad(lambda t: pos_func(t)[i]))(time),
        )


def test_keplerian_body_radial_velocity(time, system):
    body = system.bodies[0]
    _ = body.radial_velocity(time)
    _ = body.radial_velocity(time, semiamplitude=1.0)


def test_keplerian_body_impact_parameter(system):
    body = system.bodies[0]
    plx_factor = constants.au if body.parallax else None
    x, y, z = body.relative_position(body.time_transit, parallax=plx_factor)
    assert_allclose(
        (jnp.sqrt(x**2 + y**2) / system.central.radius),
        body.impact_param,
    )
    assert jnp.all(z > 0)


def test_keplerian_body_coordinates_match_batman(time, system):
    _rsky = pytest.importorskip("batman._rsky")
    body = system.bodies[0]
    with jax.enable_x64(True):
        r_batman = _rsky._rsky(
            np.array(time, dtype=np.float64),
            float(body.time_transit),
            float(body.period),
            float(body.semimajor),
            float(body.inclination),
            (float(body.eccentricity) if body.eccentricity else 0.0),
            (float(body.omega_peri) if body.omega_peri else 0.0),
            1,
            1,
        )
        m = r_batman < 100.0
        assert m.sum() > 0

        x, y, z = body.relative_position(
            time, parallax=constants.au if body.parallax else None
        )
        r = jnp.sqrt(x**2 + y**2)

        # Make sure that the in-transit impact parameter matches batman
        assert_allclose(r_batman[m], r[m])

        # In-transit should correspond to positive z in our parameterization
        assert np.all(z[m] > 0)

        # Therefore, when batman doesn't see a transit we shouldn't be transiting
        no_transit = z[~m] < 0
        no_transit |= r[~m] > 2
        assert np.all(no_transit)


def test_keplerian_body_coordinates_parallax(time, system):
    body = system.bodies[0]
    plx = 25e-3
    with jax.enable_x64(True):
        x, y, _z = body.relative_position(time)
        r = jnp.sqrt(x**2 + y**2)
        conv_factor = plx / constants.au if body.parallax is None else 1.0
        x_plx, y_plx, _z_plx = body.relative_position(time, parallax=plx)
        r_plx = jnp.sqrt(x_plx**2 + y_plx**2)
        assert_allclose(r * conv_factor, r_plx)


def test_keplerian_body_coordinates_orbitize(time, system):
    kepler = pytest.importorskip("orbitize.kepler")

    rv = system.radial_velocity(time)[0] / constants.m_per_s
    rv_orb = 0
    time_np = np.array(time, dtype=np.float64)
    with jax.enable_x64(True):
        for body in system.bodies:
            P = float(body.period)
            T0 = float(body.time_peri)
            ref_epoch = 0.0
            tau = ((T0 - ref_epoch) / P) % 1
            e = float(body.eccentricity if body.eccentricity else 0.0)
            Mstar = float(body.total_mass)
            # Normalization.
            # RV m/s of a 1.0 Jupiter mass planet tugging on a 1.0
            # solar mass star on a 1.0 year orbital period
            K_0 = 28.4329
            inc = float(body.inclination)

            # TODO: Double check unites and varialbe names
            if body.mass is None:
                Msini = (
                    body.radial_velocity_semiamplitude
                    / constants.m_per_s
                    / K_0
                    * np.sqrt(1.0 - e**2.0)
                    * (Mstar) ** (2.0 / 3.0)
                    * (P / 365.25) ** (1 / 3.0)
                )
                mass = float(Msini / jnp.sin(inc)) * constants.M_jup
            else:
                mass = float(body.mass)

            # orbitize >= 4 also returns the true anomaly
            ra_orb, dec_orb, rv_orb_body = kepler.calc_orbit(
                time_np,
                float(body.semimajor) / constants.au,
                e,
                inc,
                float(body.omega_peri if body.omega_peri else 0.0) + np.pi,
                float(jnp.arccos(body.cos_asc_node) if body.cos_asc_node else 0.0),
                tau,
                float(body.parallax * 1e3 if body.parallax else 1.0),
                Mstar,
                mass,
                tau_ref_epoch=ref_epoch,
            )[:3]
            rv_orb += rv_orb_body

            x, y, _z = body.relative_position(time)
            pos_factor = constants.au**-1 if body.parallax is None else 1e3
            assert_allclose(y * pos_factor, ra_orb)
            assert_allclose(x * pos_factor, dec_orb)
        assert_allclose(rv * 1e-3, -rv_orb)


def test_keplerian_rv_match_radvel(time, system):
    kepler = pytest.importorskip("radvel.kepler")
    radvel_utils = pytest.importorskip("radvel.utils")
    with jax.enable_x64(True):
        rv = system.radial_velocity(time)[0] / constants.m_per_s
        rv_radvel = 0
        for body in system.bodies:
            P = float(body.period)
            e = float(body.eccentricity if body.eccentricity else 0.0)
            if body.mass is not None:
                Msini = float(body.mass * np.sin(body.inclination)) / constants.M_jup
                K = radvel_utils.semi_amplitude(
                    Msini, P, float(body.total_mass), e, Msini_units="jupiter"
                )
            else:
                K = body.radial_velocity_semiamplitude / constants.m_per_s
            orbel_synth = np.array(
                [
                    P,
                    float(body.time_peri),
                    e,
                    float(body.omega_peri if body.omega_peri else 0.0),
                    K,
                ]
            )
            rv_radvel += kepler.rv_drive(np.array(time, dtype=np.float64), orbel_synth)
        assert_allclose(rv, rv_radvel)


def test_keplerian_body_positions_small_star(time):
    _rsky = pytest.importorskip("batman._rsky")
    with jax.enable_x64(True):
        body = (
            System(
                Central(radius=0.189, mass=0.151),
            )
            .add_body(
                period=0.4626413,
                time_transit=0.2,
                impact_param=0.5,
                eccentricity=0.1,
                omega_peri=0.1,
            )
            .bodies[0]
        )

        r_batman = _rsky._rsky(
            np.array(time, dtype=np.float64),
            float(body.time_transit),
            float(body.period),
            float(body.semimajor),
            float(body.inclination),
            (float(body.eccentricity) if body.eccentricity else 0.0),
            (float(body.omega_peri) if body.omega_peri else 0.0),
            1,
            1,
        )
        m = r_batman < 100.0
        assert m.sum() > 0

        x, y, _ = body.relative_position(time)
        r = jnp.sqrt(x**2 + y**2)
        assert_allclose(r_batman[m], r[m])


def test_keplerian_system_stack_construction():
    sys = System().add_body(period=0.1).add_body(period=0.2)
    assert sys._body_stack.stack is not None
    assert_allclose(sys._body_stack.stack.period, jnp.array([0.1, 0.2]))

    sys = (
        System()
        .add_body(period=0.1)
        .add_body(period=0.2, eccentricity=0.1, omega_peri=-1.5)
    )
    assert sys._body_stack.stack is None


def test_keplerian_system_radial_velocity():
    sys1 = System().add_body(period=0.1).add_body(period=0.2)
    sys2 = (
        System()
        .add_body(period=0.1)
        .add_body(period=0.2, eccentricity=0.0, omega_peri=0.0)
    )
    assert sys1._body_stack.stack is not None
    assert sys2._body_stack.stack is None
    # with pytest.raises(ValueError):
    #     sys1._body_stack.stack.radial_velocity(0.0)

    for t in [0.0, jnp.linspace(0, 1, 5)]:
        assert_allclose(
            sys1.radial_velocity(t),
            sys2.radial_velocity(t),
            # TODO(dfm): I'm not sure why we need to loosen the tolerance here,
            # but the ecc=0 model doesn't give the same results as the ecc=None
            # model otherwise.
            atol={
                jnp.float32: 5e-6,
                jnp.float64: 1e-12,
            },
        )


def test_keplerian_system_position():
    sys1 = System().add_body(period=0.1).add_body(period=0.2)
    sys2 = (
        System()
        .add_body(period=0.1)
        .add_body(period=0.2, eccentricity=0.0, omega_peri=0.0)
    )
    for t in [0.0, jnp.linspace(0, 1, 5)]:
        x1, y1, z1 = sys1.position(t)
        x2, y2, z2 = sys2.position(t)
        assert_allclose(x1, x2)
        assert_allclose(y1, y2)
        assert_allclose(z1, z2)


def body_vmap_func1(body, x):
    return body.radius * x


def body_vmap_func2(body, x):
    return body.radius * x["x"]


def body_vmap_func3(body, x):
    return {"y": body.radius * x}


def body_vmap_func4(body, x):
    del body
    return {"y": x}


@pytest.mark.parametrize(
    "func, in_axes, out_axes, args",
    [
        (body_vmap_func1, None, 0, (jnp.linspace(0.0, 2.0, 3),)),
        (body_vmap_func1, 0, 0, (jnp.linspace(0.0, 2.0, 6).reshape(2, 3),)),
        (body_vmap_func1, (0,), 0, (jnp.linspace(0.0, 2.0, 6).reshape(2, 3),)),
        (body_vmap_func1, (1,), 0, (jnp.linspace(0.0, 2.0, 6).reshape(3, 2),)),
        (body_vmap_func2, None, 0, ({"x": jnp.linspace(0.0, 2.0, 3)},)),
        (body_vmap_func2, {"x": None}, 0, ({"x": jnp.linspace(0.0, 2.0, 3)},)),
        (
            body_vmap_func2,
            {"x": 0},
            0,
            ({"x": jnp.linspace(0.0, 2.0, 6).reshape(2, 3)},),
        ),
        (body_vmap_func3, None, 0, (jnp.linspace(0.0, 2.0, 3),)),
        (body_vmap_func3, None, 1, (jnp.linspace(0.0, 2.0, 3),)),
        (body_vmap_func3, None, {"y": 1}, (jnp.linspace(0.0, 2.0, 3),)),
        (body_vmap_func4, None, None, (jnp.linspace(0.0, 2.0, 3),)),
    ],
)
def test_body_vmap(func, in_axes, out_axes, args):
    central = Central()
    vmap_sys = (
        System(central)
        .add_body(radius=0.5, period=1.0)
        .add_body(radius=0.8, period=1.0)
    )
    no_vmap_sys = (
        System(central)
        .add_body(radius=0.5, period=1.0, eccentricity=0.1, omega_peri=0.1)
        .add_body(radius=0.8, period=1.0)
    )

    result1 = vmap_sys.body_vmap(func, in_axes=in_axes, out_axes=out_axes)(*args)
    result2 = no_vmap_sys.body_vmap(func, in_axes=in_axes, out_axes=out_axes)(*args)
    assert_pytree_allclose(result1, result2)


@pytest.mark.parametrize("eccentricity", [0.0, 0.2, 0.8])
@pytest.mark.parametrize("use_time_peri", [False, True])
def test_keplerian_apastron_transit_sin_cos(eccentricity, use_time_peri):
    period = 6.27
    ref_time = 1.5

    def make_body(e, s, c):
        kwargs = {
            "period": period,
            "impact_param": 0.4,
            "eccentricity": e,
            "sin_omega_peri": s,
            "cos_omega_peri": c,
        }
        if use_time_peri:
            kwargs["time_peri"] = ref_time
        else:
            kwargs["time_transit"] = ref_time
        return System(Central(mass=1.0, radius=1.0)).add_body(**kwargs).bodies[0]

    e0 = jnp.asarray(eccentricity)
    s0 = jnp.asarray(-1.0)
    c0 = jnp.asarray(0.0)
    body = make_body(e0, s0, c0)

    assert_allclose(body.time_ref, -0.5 * period)
    if use_time_peri:
        assert_allclose(body.time_transit, ref_time + 0.5 * period)
    else:
        assert_allclose(body.time_peri, ref_time - 0.5 * period)

    x, y, z = body.relative_position(body.time_transit)
    assert_allclose(jnp.sqrt(x**2 + y**2) / body.central.radius, body.impact_param)
    assert z > 0

    def target_time(e, s, c):
        b = make_body(e, s, c)
        return b.time_transit if use_time_peri else b.time_peri

    de, ds, dc = jax.grad(target_time, argnums=(0, 1, 2))(e0, s0, c0)
    expected_dc = (
        period / (2 * jnp.pi) * (1 + eccentricity) ** 1.5 / jnp.sqrt(1 - eccentricity)
    )
    if use_time_peri:
        expected_dc = -expected_dc

    assert jnp.all(jnp.isfinite(jnp.array([de, ds, dc])))
    assert_allclose(de, 0.0, atol=1e-6)
    assert_allclose(ds, 0.0, atol=1e-6)
    assert_allclose(dc, expected_dc)


def test_keplerian_apastron_transit_float32_accuracy():
    with jax.enable_x64(True):

        def make_body(omega, e, dtype):
            return (
                System(Central(mass=dtype(1.0), radius=dtype(1.0)))
                .add_body(
                    period=dtype(6.27),
                    time_transit=dtype(0.0),
                    impact_param=dtype(0.3),
                    eccentricity=e,
                    omega_peri=omega,
                )
                .bodies[0]
            )

        def time_peri(omega, e, dtype):
            return make_body(omega, e, dtype).time_peri

        def rv_at_times(omega, e, dtype):
            t = jnp.linspace(dtype(-3.0), dtype(3.0), 7)
            return jnp.sum(make_body(omega, e, dtype).radial_velocity(t))

        for degrees in (
            -0.3,
            -0.1,
            -0.03,
            -0.01,
            -0.001,
            0.0,
            0.001,
            0.01,
            0.03,
            0.1,
            0.3,
        ):
            omega = np.radians(-90.0 + degrees)
            e32, e64 = jnp.float32(0.2), jnp.float64(0.2)
            w32, w64 = jnp.float32(omega), jnp.float64(omega)

            t32 = time_peri(w32, e32, jnp.float32)
            t64 = time_peri(w64, e64, jnp.float64)
            if degrees != 0.0:
                assert_allclose(t32, jnp.float32(t64), atol=1e-5, rtol=1e-5)
            else:
                # float32(-pi/2) and float64(-pi/2) lie on opposite sides of -pi/2,
                # so time_peri agrees modulo period while derivatives match directly.
                phase32 = 2 * jnp.pi * t32 / jnp.float32(6.27)
                phase64 = 2 * jnp.pi * t64 / jnp.float64(6.27)
                assert_allclose(
                    jnp.sin(phase32), jnp.float32(jnp.sin(phase64)), atol=1e-5
                )
                assert_allclose(
                    jnp.cos(phase32), jnp.float32(jnp.cos(phase64)), atol=1e-5
                )

            gw32, ge32 = jax.grad(time_peri, argnums=(0, 1))(w32, e32, jnp.float32)
            gw64, ge64 = jax.grad(time_peri, argnums=(0, 1))(w64, e64, jnp.float64)
            assert_allclose(gw32, jnp.float32(gw64), atol=1e-4, rtol=1e-4)
            assert_allclose(ge32, jnp.float32(ge64), atol=1e-4, rtol=1e-4)

            grv32 = jax.grad(rv_at_times, argnums=0)(w32, e32, jnp.float32)
            grv64 = jax.grad(rv_at_times, argnums=0)(w64, e64, jnp.float64)
            assert_allclose(grv32, jnp.float32(grv64), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("eccentricity", [0.0, 0.2, 0.9])
def test_keplerian_apastron_analytical_derivatives(eccentricity):
    period = 6.27

    def time_peri(params):
        omega, e = params
        return (
            System(Central(mass=1.0, radius=1.0))
            .add_body(
                period=period,
                time_transit=0.0,
                eccentricity=e,
                omega_peri=omega,
            )
            .bodies[0]
            .time_peri
        )

    params = jnp.array([-0.5 * jnp.pi, eccentricity])
    grad = jax.grad(time_peri)(params)
    hess = jax.hessian(time_peri)(params)

    expected_domega = (
        period / (2 * jnp.pi) * (1 + eccentricity) ** 1.5 / jnp.sqrt(1 - eccentricity)
    )
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.all(jnp.isfinite(hess))
    assert_allclose(grad[0], expected_domega)
    assert_allclose(grad[1], 0.0, atol=1e-5)


@pytest.mark.parametrize(
    "omega_peri",
    [-jnp.pi, -0.5 * jnp.pi, 0.0, 0.5 * jnp.pi, jnp.pi, 1.5 * jnp.pi],
)
def test_keplerian_boundary_angles_and_circular_limit(omega_peri):
    t = jnp.linspace(-5.0, 5.0, 25)
    central = Central(mass=1.0, radius=1.0)

    circ = System(central).add_body(period=6.27, time_transit=0.3, impact_param=0.4)
    ecc0 = System(central).add_body(
        period=6.27,
        time_transit=0.3,
        impact_param=0.4,
        eccentricity=0.0,
        omega_peri=omega_peri,
    )
    for c_coord, e_coord in zip(
        circ.relative_position(t), ecc0.relative_position(t), strict=True
    ):
        assert_allclose(c_coord, e_coord, atol={jnp.float32: 5e-5, jnp.float64: 1e-12})
    assert_allclose(
        circ.radial_velocity(t),
        ecc0.radial_velocity(t),
        atol={jnp.float32: 5e-6, jnp.float64: 1e-12},
    )

    ecc = (
        System(central)
        .add_body(
            period=6.27,
            time_transit=0.3,
            impact_param=0.4,
            eccentricity=0.3,
            omega_peri=omega_peri,
        )
        .bodies[0]
    )
    x, y, z = ecc.relative_position(ecc.time_transit)
    assert_allclose(jnp.sqrt(x**2 + y**2) / central.radius, ecc.impact_param)
    assert z > 0
