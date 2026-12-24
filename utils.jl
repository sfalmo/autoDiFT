using FFTW
using Enzyme.EnzymeRules: FwdConfigWidth, AugmentedReturn, RevConfigWidth


# Convolutions implemented via the convolution theorem and fast Fourier transforms:

function conv_fft!(result::Vector, f::Vector, g::Vector; dx::Real=0.01)
    result .= irfft(rfft(f) .* rfft(g), length(f)) * dx
    nothing
end

function conv_fft(f, g; dx)
    result = zero(f)
    conv_fft!(result, f, g; dx)
    result
end


# Tell Enzyme how to differentiate convolutions (see the documentation for more details on specifying custom forward and reverse rules):

EnzymeRules.inactive_kwarg(func::typeof(conv_fft!), args...; kwargs...) = nothing

function EnzymeRules.forward(config::FwdConfigWidth{1}, func::Const{typeof(conv_fft!)}, ::Type{Const{Nothing}}, result::Union{Const,Duplicated}, f::Union{Const,Duplicated}, g::Union{Const,Duplicated}; kwargs...)
    if !(result isa Const)
        make_zero!(result.dval)
        if !(f isa Const)
            func.val(result.val, f.dval, g.val; kwargs...)
            result.dval .+= result.val
        end
        if !(g isa Const)
            func.val(result.val, f.val, g.dval; kwargs...)
            result.dval .+= result.val
        end
    end
    func.val(result.val, f.val, g.val; kwargs...)
    nothing
end

function EnzymeRules.augmented_primal(config::RevConfigWidth{1}, func::Const{typeof(conv_fft!)}, ::Type{Const{Nothing}}, result::Duplicated, f::Duplicated, g::Duplicated; kwargs...)
    func.val(result.val, f.val, g.val; kwargs...)
    AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfigWidth{1}, func::Const{typeof(conv_fft!)}, ::Type{Const{Nothing}}, tape, result::Duplicated, f::Duplicated, g::Duplicated; kwargs...)
    df = similar(f.dval)
    func.val(df, result.dval, g.val; kwargs...)
    f.dval .+= df
    dg = similar(g.dval)
    func.val(dg, f.val, result.dval; kwargs...)
    g.dval .+= dg
    make_zero!(result.dval)
    (nothing, nothing, nothing)
end


# Define helper function to wrap closures in Enzyme.Duplicated (necessary for proper handling of closed-over variables in autodiff calls):

make_duplicated_closure(f) = Duplicated(f, Enzyme.make_zero(f))


# Weight functions for the Percus functional:

function get_weights_Percus(xs)
    xs = xs .- xs[begin]
    dx = xs[2]
    L = xs[end] + dx
    R = 0.5
    @assert L >= 2*R "To construct the Percus weight functions, the system must have a length of at least 2R."
    @assert count(xs .≈ R) == 1 "The grid is not suitable for the construction of the Percus weight functions. R must be a multiple of dx."
    ω0 = zero(xs)
    ω0[xs.≈R] .= 0.5 / dx
    ω0[2:end] += reverse(ω0[2:end])
    ω1 = zero(xs)
    ω1[xs.<R] .= 1
    ω1[xs.≈R] .= 0.5
    ω1[2:end] += reverse(ω1[2:end])
    ω0, ω1
end


# Routines for Picard iteration and for self-consistent solution of the Euler-Lagrange equation:

function iterate_Picard(rhs, x_init; α::Real=0.03, maxiter::Int=10000, tol::Real=max(eps(eltype(x_init)(1e3)), 1e-8), constrain=identity)
    x, x_rhs = copy(x_init), zero(x_init)
    i = 0
    while true
        x_rhs .= rhs(x)
        Δxmax = maximum(abs, x .- x_rhs)
        x .= (1 - α) .* x .+ α .* x_rhs
        x .= constrain(x)
        i += 1
        if Δxmax < tol
            println("Converged (step = $(i), residue = $(Δxmax) < $(tol) = tolerance)")
            break
        end
        if !isfinite(Δxmax) || i >= maxiter
            println("Did not converge (step = $(maxiter), residue = $(Δxmax), tolerance = $(tol))")
            return nothing
        end
    end
    x
end