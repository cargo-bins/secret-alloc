# secret-alloc 原型说明（2026-12-05）

对应用户的《Secret allocator 设计笔记》。Rust 1.100.1 stable 编译、测试；Miri（nightly 2026-12-04）跑池逻辑。

## 待核实项结论

1. **memfd_secret 默认开启：Linux 6.5 起。** v6.4 `mm/secretmem.c` 是 `static bool secretmem_enable __ro_after_init;`，v6.5 是 `= 1`（commit b758fe6d "mm/secretmem: make it on by default"）。6.5+ 仍可用 `secretmem.enable=0` 关掉，此时 syscall 返回 ENOSYS；还需要 CONFIG_SECRETMEM 和支持 set_direct_map 的架构。
   - 实测（6.18）：`RLIMIT_MEMLOCK` 在 mmap 时检查（`mlock_future_ok`），超额返回 EAGAIN；nobody + 64 KiB 限额下 32 KiB 成功、1 MiB 失败。内核自己给 VMA 加 `VM_LOCKED | VM_DONTDUMP`。
   - **新内核改了计费（2026-12-05 在 CI 上撞到）**：上游 7.3（commit 97d34aa65c29，CVE-2026-93243）起，memfd_secret 页在**第一次缺页时**按**用户**（`user_struct->locked_vm`，同一用户的所有进程共享）计入 `RLIMIT_MEMLOCK`，超额时那次访问直接 **SIGBUS**；mmap 不再检查、不再返回 EAGAIN，`CAP_IPC_LOCK`/root 也不再豁免，`VmLck` 里看不到。已 backport 到 Debian 6.1.192 / 6.12.113 和 GitHub runner 的 Ubuntu `7.0.0-1020-azure`。
   - 对策：映射后先从 `/dev/zero` `read()` 进去把每页预缺页。内核态写入遇到计费失败只返回 EFAULT，不发信号；失败就 munmap（计费随 inode 释放）并退到下一级。`MADV_POPULATE_WRITE` 对 secretmem 返回 EINVAL（不支持 GUP），不能用。在 runner 上验证：64 KiB 限额下第二个 48 KiB 区域在 16 KiB 处 EFAULT，进程不死。
   - 副作用：预缺页会占用同一用户其他进程也在用的额度；整块区域一次性计费。
2. **`Vec::shrink_to_fit` 遇 `Err`：** `RawVecInner::shrink_to_fit` → `handle_error` → `handle_alloc_error`，默认 abort。`try_shrink_to_fit` / `try_shrink_to` 存在但 unstable（`vec_fallible_shrink`, #152350）。
   - 另外：`RawVec::set_ptr_and_cap` **忽略 allocator 返回的切片长度**，capacity 记的是请求值。所以返回整个 slot 对 Vec 没有收益，而 dealloc 时 layout 常小于 slot，"整 slot 清零"是必须的。
3. **1.100 的 `Allocator` trait 与笔记一致**：六个方法、`&A`/`&mut A` impl、`Box::new_in`、`Box::from_raw_in`、`Vec::new_in`/`with_capacity_in`/`from_raw_parts_in` 都是 `stable(since = "1.100.0")`。`GlobalAllocator`/`AllocatorClone`/`StaticAllocator`（core）和 `AllocatorNightly`（alloc）在 `allocator_ext` #163177 下。`Box::try_new_in`、`Vec::try_with_capacity_in` 也还在 `allocator_ext`。
   - 补充：`Vec<T, A>` 只对 `Global` 实现 `Default`，`mem::take` 不能用于 `SecretVec`。

## 对设计笔记第 7 节的修正

- grow/shrink 的 `new_layout.align()` **可以和 old 不同**。shrink"永不失败"只在指针已满足新对齐时成立；否则只能搬家（可能失败）。Vec/Box 从不改对齐，实际不会遇到。原型：对齐满足就原地，否则 allocate+copy+dealloc。
- shrink 清零范围应是 `[new_size, slot_len)`，不是 `[new_size, old_size)`：调用方可以写满 allocate 返回的超额部分，`old_layout.size()` 只需落在 `[请求值, 返回值]` 内。
- `grow_zeroed` 原地成功时要显式清 `[old_size, new_size)`（理由同上）；搬家时新块本来就是零，不用清。
- trait 文档规定 allocator 不得读写"currently allocated"的内存，所以所有清零都只能发生在块被交回的那一刻（dealloc/grow/shrink 内），原型照此实现。
- size 为 0 的 layout：返回 dangling，不碰池。

## fork（第 8 节）补充

- 所有级别统一用 `MADV_DONTFORK`（不用 WIPEONFORK），子进程访问旧指针一律 fault。
- **地址复用风险**：DONTFORK 之后子进程里旧地址是空洞，后续 mmap 可能落在那里；子进程 drop 继承来的 `SecretVec` 时就会把新块当旧块清零并释放。原型在 child handler 里用 `MAP_FIXED_NOREPLACE` 放 `PROT_NONE` 占位，并记录 dead range，dealloc 落在 dead range 时是 no-op。
- 所以子进程 drop 继承来的 `Vec<u8, SecretAlloc>` 是安全的，但 drop 时会碰内容的类型（`Zeroizing<..>` 等）会 SIGSEGV。
- prepare handler 持有池锁跨过 fork，子进程不会继承一把被别的线程锁住的 mutex。

## 原型覆盖

- backing：memfd_secret → mlock 匿名页 → Plain（`min_backing` 允许时）；每个 region 两侧 guard page；`MADV_DONTDUMP` + `MADV_DONTFORK`；ENOSYS/EPERM 后不再尝试 memfd_secret，EAGAIN 下次重试。
- 池：页堆（每 region 一张页元数据表，first-fit）+ 16 B…page/2 的 2 的幂 size class（每个 span 一页，bitmap 在块外）；> page/2 走连续页段；对齐 > 页大小返回 Err。
- 语义：allocate 返回整个 slot；allocate_zeroed 不 memset；dealloc 整 slot/整段清零（zeroize）；grow 先在 slot 内、页段向后扩展，否则搬家；shrink 原地并把页段尾部整页还给页堆。重复 free/未知指针只计数（不能 panic）。
- API：`SecretAlloc<B = Auto>`（ZST）、`SecretVec<T, B>/SecretBox<T, B>/SecretBytes<B>`、`B::init(PoolConfig)`（`init` 是 `Auto::init` 的简写）、`B::backing_kind()`、`B::stats()`、`try_vec_with_capacity`、`try_bytes_from`、`TryVecExt::{try_push, try_extend_from_slice}`、`try_box_in`。
- 测试 16 个（root 和 nobody+8 MiB memlock 都通过；release 也通过）；Miri 跑其中 11 个非 OS 测试通过。变异测试：去掉 dealloc 清零、只清 16 字节、去掉 shrink 尾部清零、去掉 DONTFORK、去掉占位，各自都有测试失败。

## 多 backend 与 min_backing（用户 2026-12-05 决定）

- `FailClosed/Degrade` 换成 `PoolConfig::min_backing: Option<BackingKind>`：池不会用比它更弱的 backing，`None` 取 backend 的默认值。
- backend 是 `SecretAlloc` 的类型参数（sealed trait `Backend`），每个 backend 一个独立的进程级池：
  - `Auto`（默认）：memfd_secret → mlock → plain，默认 `min_backing = Mlocked`，即默认拒绝退到普通内存；
  - `MemfdSecret`、`Mlocked`、`Plain`：只用这一种，拿不到就 `AllocError`。
- fork handler 按固定顺序锁住所有已初始化的池。
- 代价：`SecretAlloc` 不再是 unit struct，值要写成 `SecretAlloc::new()` / `SecretAlloc::default()`。

## review（6203634832）后的改动

- 映射过程不再在预留区里留空洞：匿名页用 `mprotect` 把占位改成可写（失败时什么都不变）再 `mlock`；memfd_secret 先映射到内核选的地址、预缺页，再 `mremap(MAYMOVE|FIXED)` 一步盖到占位上。
- fork：prepare/parent/child 不再分配内存（guard 存在静态里，由创建锁保护）；创建池时持有一把全局创建锁，prepare 先拿它，所以不会漏掉正在创建的池；`pthread_atfork` 失败时池拒绝映射、`init` 返回 `AtFork`。child 里元数据只移动或泄漏，不调用 free。
- `on_degrade` 改为解锁后调用（panic 则 abort）。
- 每个 size class 的空闲 span 链表改成侵入式双向链表，`deallocate` 不再分配；每个 class 保留最后一个空 span，避免反复建页。
- dealloc 先查活块再查 fork 前的旧区间；新区域如果和旧区间重叠（占位映射失败时）就拒绝。
- 测试：逻辑测试改用 Plain 池（新内核按用户计费，并行测试会互相吃额度）；memlock 测试改成“不会 SIGBUS”的性质测试，新旧内核都适用；guard page 测试改查 `/proc/self/maps`。
- 第二轮 review：`mremap(MREMAP_FIXED)` 会先拆掉目标再可能失败（ENOMEM），这时预留区中间可能已有空洞，只拆两个 guard page、泄漏中间那段地址（不占内存）；`/dev/zero` 打不开（不存在或无权限）时当作不支持 memfd_secret（第三轮：仍然每个区域打开一次，进程级 fd 可能被别人 close/dup2 掉，导致“清零”读到别的数据；EMFILE 之类的临时错误也不能永久关掉 memfd_secret）；fork 测试的 SIGSEGV 改在孙进程里触发（也覆盖了第二代 fork 的重置）；`dead` 在映射时预留容量，fork 子进程里不再分配。
- 设计注意：活着的 memfd_secret 映射会阻止休眠，池不归还区域，所以用过 memfd_secret 的进程退出前都会阻止休眠。

## 分层重构（PR #1 review，2026-12-06）

- `sys`：每种 OS 机制一个页粒度 Allocator（Linux `MemfdSecret`/`Mlock`，macOS/BSD `Mlock`，Windows `VirtualLock`，各平台 `Plain`），上面是 `Best`/`BestOrPlain`。每次分配独立映射、带 guard page，后面预留空余地址，grow 时原地提交更多页。
- Region：一段连续预留地址，从头按需提交；最新的 region 原地扩展，大块保持连续、在末尾时可以不复制地变大。memfd_secret 的文件大小只能设置一次（secretmem 拒绝改大小，`ftruncate` 返回 EINVAL），所以预留时就把文件设成整段大小，扩展时按偏移映射新的部分、预缺页再 mremap 到位；页只有在被访问时才分配、计费。
- `Strategy`：可插拔的布局策略（默认 `SizeClass`）。`Heap<S>` 负责内存、锁、fork 和所有清零：只交出请求的长度，释放前清零，原地缩小后清尾，策略不能原地 grow/shrink 时退回到“分配 + 复制 + 清零”。把空闲链表写在空闲块里的策略设 `FREE_IS_ZERO = false`，`allocate_zeroed` 会补清零。
- `SliceAlloc`：在调用者给的缓冲区上跑策略，drop 时清零整块缓冲区。`ZeroOnDealloc<A>`：给任意 Allocator 加释放清零，代价是没有原地 grow/shrink。
- fork：进程级池仍在 fork 子进程里立即重置；用户自建的 `Heap` 在子进程里第一次使用时按 fork 代数惰性重置（fork 时不能有别的线程正在用它）。

## Strategy 改为包装底层 Allocator（PR #1 review，2026-12-11）

- 去掉 `Strategy` trait 和 `Heap<S>`。策略就是一个 Allocator，从底层 Allocator 要内存或复用已有内存：`SizeClass<A: Source = sys::Best>`。
- `Source`：底层 Allocator 的扩展 trait，方法都有默认实现。`allocate_growable` 分配时预留原地增长的地址空间；`grow_in_place` 不移动地变大（`Allocator::grow` 可以移动，而策略的活块在 chunk 里，不能移动）；`backings`/`backing_of` 用于统计和 `on_degrade`。`sys` 的各分配器都实现了它，`Global`/`System` 用默认实现。
- 内存管理、fork 隔离、memfd 文件都交给 `sys` 层：`SizeClass` 的 chunk 都是 `sys` 分配，fork 子进程里由 `sys` 注册表立即隔离；`SizeClass` 只在子进程里忘掉 chunk 和簿记。
- `SizeClass` 自己清零，保留原地 grow/shrink（见卡片上的选择）；第三方分配器（例如 talc 5 的 `AllocatorSource`，它用 allocator-api2 的 trait，需要一个小适配器）套 `ZeroOnDealloc`，测试里有示例。
- `SliceAlloc` 现在固定用 `SizeClass` 的布局，`SliceAlloc::with_page_size` 指定页大小。

## 没做

mseal、空闲 region 归还 OS、按 size class 分锁、region 查找用线性扫描、loom、`with_secret` 闭包 API。

## 粗测（release，memfd_secret）

32 B / 1 KiB：约 70 ns/次（Global 约 15 ns）；64 KiB：约 5 µs/次（Global 约 1.6 µs）。

### 3bf7ebf 的 review 修改

- `sys` 注册表锁只保护记录：mmap/munmap 和擦除都在锁外做，压力测试不再需要每轮 sleep。
- `Source` 新增 `inherited_by_fork_children`（默认 true；`sys` 为 false）和 `wipes_on_deallocate`（`sys` 为 true）：`Global`/`System` 上的 `SizeClass` 在 fork 子进程里继续用原来的内存；`sys` 的块释放时已擦除，`SizeClass` 不再擦两遍。
- `SizeClass::with_config` 改收 `SizeClassConfig`（`chunk_bytes`/`region_bytes`/`page_bytes`；当时还有 `on_degrade`，后来删了），`PoolConfig` 通过 `size_class` 字段内嵌它。
- 文档写明：talc 这类把元数据放在内存里的分配器套在 `sys` 上时，fork 子进程第一次使用会出错（内存已被隔离）。

### 懒初始化（2026-12-24）

- `memfd_secret` 文件存在期间会阻止休眠。`Backend::init` 默认（`reserve_bytes == 0`）不再映射任何内存，池在第一次分配时才创建 memfd；只有设置了 `reserve_bytes` 才会预先映射。`init` 的返回值改为 `Option<BackingKind>`，未映射时为 `None`。
- 新增集成测试 `tests/lazy_init.rs`（独立进程，池是新的）：`init` 之后没有 secretmem fd，第一次分配后才有。

### 分两层：基础分配器不释放，`Reclaim` 负责懒创建和归还（2026-12-24）

- `SizeClass` 等基础分配器保持简单：不做懒初始化，拿到的内存一直留着。
- 新增通用包装 `Reclaim<A, F = fn() -> A>`：第一次分配时用 `F` 创建 `A`，最后一个块释放后把 `A` drop 掉（内存还给系统，memfd_secret 文件随之关闭）。`pin` 创建并永久保留；`inspect` 查看当前的 `A`。（`live` 计数已在 review 后去掉，改用 `Idle`，见下。）
- 全局池现在是 `Reclaim<SizeClass<Kinds>, Box<dyn Fn>>`：只在存有 secret 时阻止休眠。`reserve_bytes > 0` 时 `init` 会 `pin`，池一直保留内存。
- fork：prepare 拿的是 `Reclaim` 的锁（所有对内部 heap 的访问都经过它），child 里对存在的 heap 调用 `reset_after_fork`。
- 代价：每次调用多一把锁；反复分配、释放同一个块时，每次都要重新创建和销毁 heap（memfd_secret 的创建加映射）。
- review 修改：`Reclaim` 不再自己计数，而是问 `A` 是否空闲（新 trait `Idle`，`SizeClass` 用 `Pages` 里的活块计数实现）。这样零大小块、double free、fork 子进程里继承的块都不会影响释放。零大小块不经过 `A`。
- 全局池的 `on_degrade` 不再在锁内调用：heap 只把降级记到原子变量里，`SecretAlloc` 在锁外报告，每种 backing 每个进程只报告一次（fork 子进程重新开始）。
- `init` 检查 `page_bytes`（返回 `InitError::PageBytes`），因为 heap 要到第一次分配才创建，那里不能 panic。`pin` 只在成功时生效。

### 可维护性和实际使用 review 后的改动（2026-12-25）

- 去掉全局配置：删除 `init`、`PoolConfig`、`InitError`。`SecretAlloc<B>` 只用固定默认值；需要配置时用自己持有的 `SecretHeap<B>`（`SecretHeap::new(HeapConfig)` 在构造时检查配置，返回 `ConfigError::{PageBytes, NoBacking}`），用 `&heap` 分配。库应该用 `SecretAlloc<Auto>`，配置留给应用。
- `reserve_bytes` 拆成 `HeapConfig::keep_memory`（从第一次分配起一直保留内存）和 `heap.reserve(n)`（现在就映射，返回最弱的 backing；不 pin，heap 下次空闲时还掉）。
- 删除 `on_degrade`：降级可以用 `backing_kind()`/`stats()` 查询，回调带来的锁和重入问题不值得。
- fork 支持移到 cargo feature `fork`（默认关）：atfork 处理、子进程关闭 memfd、`PROT_NONE` 隔离、heap 的 generation 检查（`src/heap/fork.rs`）、`sys` 注册表的 dead 列表都在 feature 后面。基础部分保留 `MADV_DONTFORK` 和 `O_CLOEXEC`。没开 feature 时，fork 子进程只能 `exec` 或 `_exit`，在那之前仍持有父进程的 memfd fd。
- 公开 API 缩小：`sys`、`Source`、`Idle`、`Reclaim`、`SizeClass`、`SizeClassConfig`、`SliceAlloc`、`ZeroOnDealloc` 只在 `unstable` feature 下公开。
- 新增 `Secret<T>`（`Debug` 输出 `Secret([REDACTED])`，没有 `Deref`/`Display`，用 `expose` 读；`Secret<Vec<u8, A>>::expose_str`），和读取 helper `try_read_to_end`/`try_read_exact`（直接读进 secret 内存，分配失败返回 `ErrorKind::OutOfMemory` 而不是 abort）。
- README 加了用法示例、设置建议（桌面用默认，服务器用 `keep_memory` + `reserve`）和限制：memfd_secret 页不能被内核 pin（`O_DIRECT`、io_uring 注册缓冲区、`vmsplice` 返回 `EFAULT`），7.3 起按用户计入 `RLIMIT_MEMLOCK`。
- CI 跑默认、`--features fork`、`--all-features` 三种组合。

#### review 6505707460 后

- 进程级池改成 `static POOLS: [Reclaim<Pool>; 4]` 常量（`Reclaim` 本来就是懒创建），去掉 `OnceLock`、`new_pool` 和 fork 的 `CREATE` 锁。
- `try_read_to_end` 只把新增的空间清零一次（之前每次读都清零整个剩余容量，大 reserve 时是平方复杂度）；文档写明预留时要多留一个字节，长度已知时用 `try_read_exact`。
- 一次失败的分配或 `reserve` 不再丢掉之前 `reserve` 映射的内存（只释放这次调用新建的 heap）。
- README 示例改用无缓冲的 `File`：`Stdin`、`BufReader` 会在普通堆上的缓冲区里留一份副本。
- fork 文档：没开 `fork` 时不能在分配 secret 之后 daemonize（子进程的其它映射会落到原来的位置，heap 会在里面分配块，没有任何报错）；开了 `fork` 时 `SecretHeap` 的锁不在 fork 处理里，另一个线程正在用它时 fork，子进程会卡住。
- memfd 列表移到 `fork.rs`（`MemFds` guard 类型，没开 feature 时是空实现）；需要 `fork` 的测试集中到一个 `mod fork`；新增默认构建下 `Command` 子进程拿不到 secretmem fd 的测试。

#### review 6505852564 后

- 文档：开了 `fork` 时，fork 处理函数在进程第一次分配时才注册；另一个线程在这次分配的同时 fork，子进程可能错过处理函数而卡住。要在别的线程可能 fork 之前先分配一次（任何 backend 都行）。
- `POOLS` 由 `backends!` 宏生成，并在编译期检查每个 backend 的 `INDEX` 等于它在数组里的位置。
- memfd 列表的 `cfg` 各收进一个模块（`fork::memfds`、`backing::no_memfd_list`）。
