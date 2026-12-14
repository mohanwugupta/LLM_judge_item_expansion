# Decoder Convergence Audit

Previous recorded fits: 70380. New probes use closed-form ridge or float64 L-BFGS-B with fixed penalties and two training-objective-selected nonlinear starts. First-order stationarity <=1e-4 does not establish global optimality. Hyperparameters and preprocessing use training objects only.

| family    | role                        |   fits |   stationary_fraction |   maximum_gradient |
|:----------|:----------------------------|-------:|----------------------:|-------------------:|
| linear    | known_object_reconstruction |    336 |               1       |         1.2892e-16 |
| linear    | outer                       |   1680 |               1       |         1.5738e-16 |
| linear    | selection                   |  15120 |               1       |         2.5546e-16 |
| logistic  | known_object_reconstruction |    336 |               1       |         1.0652e-07 |
| logistic  | outer                       |   1680 |               1       |         2.8699e-07 |
| logistic  | selection                   |  15120 |               1       |         4.0184e-07 |
| nonlinear | known_object_reconstruction |    576 |               0.96354 |         0.00034952 |
| nonlinear | outer                       |   2880 |               0.98194 |         0.00031906 |
| nonlinear | selection                   |  25920 |               0.99699 |         0.00037867 |
