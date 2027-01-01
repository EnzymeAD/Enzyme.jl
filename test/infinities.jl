using Enzyme, Test

# A step whose number is `-Inf` is skipped, as with a log weight of a member who is absent. The
# reverse pass evaluates that number again to know whether the step was taken.
@inline present(numbers, live, i) = Float64(live[i] ? numbers[i] : typemin(eltype(numbers)))
@inline steps(numbers, live, slots) =
    Iterators.map(i -> (; x = present(numbers, live, i), slot = slots[i]), eachindex(live))

function largest_of_bins(numbers, live, slots)
    bins = fill(-Inf, 2)
    for (; x, slot) in steps(numbers, live, slots)
        x == -Inf && continue
        bins[slot] = x > bins[slot] ? x : bins[slot]
    end
    return exp(bins[1]) + exp(bins[2])
end

struct TopAndWeight
    top::Float64
    weight::Float64
end

function add_step(bin::TopAndWeight, x)
    top = max(bin.top, x)
    kept, share = top > bin.top ? (exp(bin.top - top), 1.0) : (1.0, exp(x - top))
    return TopAndWeight(top, kept * bin.weight + share)
end

function weights_of_bins(numbers, live, slots)
    bins = fill(TopAndWeight(-Inf, 0.0), 2)
    for (; x, slot) in steps(numbers, live, slots)
        x == -Inf && continue
        bins[slot] = add_step(bins[slot], x)
    end
    return bins[1].weight + bins[2].weight
end

function central_differences(f, numbers, args...)
    return map(eachindex(numbers)) do i
        up, down = Float64.(numbers), Float64.(numbers)
        up[i] += 1.0e-6
        down[i] -= 1.0e-6
        (f(up, args...) - f(down, args...)) / 2.0e-6
    end
end

# Which patterns go wrong differs from run to run, so try each one.
@testset "$f keeps its comparison with infinity in the reverse pass" for f in (largest_of_bins, weights_of_bins)
    patterns = vec(collect(Iterators.product(ntuple(_ -> (false, true), 4)...)))
    numbers = Float32[0.3, 0.7, -0.2, 1.1]
    right = count(Iterators.product(patterns, patterns)) do (alive, second)
        live, slots = collect(alive), 1 .+ collect(second)
        slopes = zero(numbers)
        autodiff(Reverse, Const(f), Active, Duplicated(numbers, slopes), Const(live), Const(slots))
        isapprox(slopes, central_differences(f, numbers, live, slots); atol = 1.0e-4)
    end
    @test right == 256
end
