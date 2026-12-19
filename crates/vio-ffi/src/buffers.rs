/// Checks the extent through the last element, excluding trailing padding.
pub(crate) fn fits_span(
    data: *const u8,
    len_bytes: usize,
    last_index: usize,
    stride: usize,
    element_bytes: usize,
) -> bool {
    last_index
        .checked_mul(stride)
        .and_then(|offset| offset.checked_add(element_bytes))
        .is_some_and(|extent| {
            extent <= len_bytes
                && extent <= isize::MAX as usize
                && data.addr().checked_add(extent).is_some()
        })
}
