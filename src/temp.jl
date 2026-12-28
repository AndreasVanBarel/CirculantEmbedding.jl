const CE = CirculantEmbedding

"One column of Table 5 (d = 2) or Table 6 (d = 3), with the values printed there."
struct Case
    d::Int # spatial dimension
    m0::Int # number of grid points in one dimension of the original domain
    λ::Float64 # correlation length of the Matérn field
    ν::Float64 # smoothness parameter of the Matérn field
    j0::Int # number of padding points for circulant embedding
    printed::Float64 # value printed in the corresponding table column
end

const CASES = [
    ## 2D cases
    Case(2, 96, 0.2, 0.5,   0, 0.454),
    Case(2, 96, 0.2, 2.0,  53, 0.145),
    Case(2, 96, 0.2, 4.0, 110, 0.0786),
    Case(2, 96, 0.5, 0.5, 120, 0.237),
    Case(2, 96, 0.5, 2.0, 375, 0.0244),
    Case(2, 96, 0.5, 4.0, 521, 0.0156),
    ## 3D cases
    Case(3, 28, 0.2, 0.5,   2, 0.255),
    Case(3, 28, 0.2, 3.0,  11, 0.083),
    Case(3, 28, 0.2, 4.0,  15, 0.0734),
    Case(3, 28, 0.5, 0.5,  77, 0.0352),
    Case(3, 28, 0.5, 3.0, 114, 0.0038),
    Case(3, 28, 0.5, 4.0, 126, 0.0032),
]

extended_size(c::Case) = 2c.m0 + 2c.j0 + 1

covariance(c::Case) = materncovariance(c.ν, c.λ, 1.0)

"""
First column of the nested circulant matrix, as a d-dimensional array. The same as
`circulantembed(HomogeneousCovFun(covariance(c)), grid, (j0,…,j0)).A`, but the covariance
function is evaluated only once for each distinct distance.
"""
function first_column(c::Case)
    n = extended_size(c)
    k = [min(i, n - i)^2 for i in 0:n-1]
    covfun = covariance(c)
    values = fill(NaN, c.d * maximum(k) + 1)
    A = Array{Float64}(undef, ntuple(_ -> n, c.d))
    for I in CartesianIndices(A)
        r2 = sum(i -> k[i], Tuple(I))
        if isnan(values[r2+1])
            values[r2+1] = covfun(sqrt(r2) / c.m0)
        end
        A[I] = values[r2+1]
    end
    return A
end

c = CASES[8] # example case
grid = CE.RegularGrid(ntuple(_ -> c.m0 + 1, c.d)...)

@time fc = first_column(c);
covfun = HomogeneousCovFun(covariance(c))
@time ce_res = circulantembed(covfun, grid, ntuple(_ -> c.j0, c.d));

@assert fc ≈ ce_res.A # check that the first column matches the circulant embedding result
@assert fc ≈ ce_old.A # check that the first column matches the old circulant embedding result


##
N=2
grid = CE.RegularGrid(3,4)
Δs = getΔ(grid)
padding = 0

Esize = Tuple(size(grid).+padding) # Extended grid size
Psize = 2 .*Esize.-1 # Number of grid offsets, from -(Esize-1) to Esize-1, in each dimension
P = Array{Float64}(undef,Psize) # First column of the nested circulant matrix, as a tensor

n = size(P)
for I in CartesianIndices(P)
    J = CartesianIndex(ntuple(d -> I[d]==1 ? 1 : n[d]+2-I[d], Val(N))) # index of the opposite offset
    println("$I <- $J ($(J < I))")
    if J < I # P[J] has already been computed
        P[I] = P[J]
    else
        offset = ntuple(d -> 2I[d]<=n[d]+1 ? I[d]-1 : I[d]-1-n[d], Val(N))
        P[I] = covfun(Point(offset.*Δs))
    end
end

NestedCirculant(P)

## FFT Matrix test
n = 5

# let id be the identity matrix
id = Matrix{Float64}(I, n, n)

F = 1/sqrt(n) * exp.(2im * π * (0:n-1) * (0:n-1)' / n)
F = 1/sqrt(n) * [exp(2im * π * i * j / n) for i in 0:n-1, j in 0:n-1]

Fr = real.(F); Fi = imag.(F);

# tests that should hold 
@assert F * F' ≈ id # check that F is unitary
@assert norm(Fr * transpose(Fi)) ≈ 0 # check that the product of real and imaginary parts is zero
Fr * transpose(Fi)


