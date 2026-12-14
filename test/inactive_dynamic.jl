using Enzyme, Test

# A loop nest where the inner loops are inactive and have no computable trip
# count, inside an active loop, iterated through a non-specialized call
# (https://github.com/EnzymeAD/Enzyme.jl/issues/3456).
module InactiveDynamicLoops

    struct Table
        n::UInt64
    end

    struct Archetype
        tables::Vector{UInt32}
    end

    struct Query
        _archetypes::Vector{Archetype}
        _tables::Vector{Table}
    end

    function _iterate(q::Query, state::Tuple{Int, Int})
        (arch, tab) = state
        tablesv = q._tables
        while arch <= length(q._archetypes)
            @inbounds archetype = q._archetypes[arch]
            tables = archetype.tables
            while tab <= length(tables)
                table = @inbounds(tablesv[Int(tables[tab])])
                if table.n == 0
                    tab += 1
                    continue
                end
                return ((Float64(table.n),), (arch, tab + 1))
            end
            arch += 1
            tab = 1
        end
        return nothing
    end

    function run_loop(@nospecialize(iterfn), q, x)
        acc = 0.0
        state = (1, 1)
        while true
            r = iterfn(q, state)
            r === nothing && break
            ((v,), state) = r
            acc += v * x
        end
        return acc
    end

    f(x, q) = run_loop(_iterate, q, x)

end

@testset "Inactive dynamic loop nest" begin
    q = InactiveDynamicLoops.Query(
        InactiveDynamicLoops.Archetype[
            InactiveDynamicLoops.Archetype(UInt32[1]),
            InactiveDynamicLoops.Archetype(UInt32[2]),
        ],
        InactiveDynamicLoops.Table[
            InactiveDynamicLoops.Table(1), InactiveDynamicLoops.Table(2),
            InactiveDynamicLoops.Table(3),
        ],
    )
    @test InactiveDynamicLoops.f(2.0, q) == 6.0
    @test autodiff(Reverse, InactiveDynamicLoops.f, Const, Const(2.0), Const(q)) ==
        ((nothing, nothing),)
    @test autodiff(Reverse, InactiveDynamicLoops.f, Active, Active(2.0), Const(q))[1][1] ==
        3.0
end
