// OpenCode v2 CLI renders --file as a named block inside the initial title draft. Only shorten
// attachment bodies, never the surrounding human request, title instructions or main session.
function titleExcerpt(text) {
    if (text.length <= 16384) return text;
    const opening = '\n<message>\n', closing = '\n</message>\n';
    const begin = text.indexOf(opening), end = text.lastIndexOf(closing);
    if (begin < 0 || end <= begin + opening.length) return text;
    const at = begin + opening.length, body = text.slice(at, end);
    const file = /(^|\n)(<file name="[^"\r\n]+">\r?\n)([\s\S]*?)(\r?\n<\/file>)(?=\r?\n|$)/g;
    // A file-only session has no separate statement of the goal: leave its title alone.
    if (!body.replace(file, '').replace(/["\s]/g, '')) return text;
    const short = body.replace(file, (block, newline, tag, data, close) => {
        if (data.length <= 16384) return block;
        let head = data.slice(0, 2048), tail = data.slice(-2048);
        if (/[\uD800-\uDBFF]$/.test(head)) head = head.slice(0, -1);
        if (/^[\uDC00-\uDFFF]/.test(tail)) tail = tail.slice(1);
        return `${newline}${tag}${head}\n[… attachment excerpt for title …]\n${tail}${close}`;
    });
    return text.slice(0, at) + short + text.slice(end);
}

export default {
    id: 'polystrata.attachment-title',
    async setup(ctx) {
        await ctx.session.hook('title', ({model, messages}) => {
            if (model.providerID !== (ctx.options.providerID ?? 'phoenix') ||
                model.id !== (ctx.options.modelID ?? 'inkling-2-mini') || messages.length !== 1) return;
            const [m] = messages;
            if (m.role !== 'user' || m.content.length !== 1 || m.content[0].type !== 'text') return;
            const part = m.content[0], text = titleExcerpt(part.text);
            if (text !== part.text) messages[0] = {...m, content: [{...part, text}]};
        });
    },
};
