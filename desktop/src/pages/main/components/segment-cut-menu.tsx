import { Scissors } from 'lucide-react'
import { m } from '~/paraglide/messages.js'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '~/components/ui/dropdown-menu'

export type CutSide = 'above' | 'below'

/**
 * Drops every line before or after this one in one go, for the extra a call capture picks up
 * before the call starts or after it ends. The audio stays as it was.
 */
export function SegmentCutMenu({ index, total, onCut }: { index: number; total: number; onCut: (index: number, side: CutSide) => void }) {
	return (
		<DropdownMenu modal={false}>
			<DropdownMenuTrigger asChild>
				<button
					type="button"
					aria-label={m.cutLines()}
					title={m.cutLines()}
					className="mt-[3px] flex h-5 w-5 shrink-0 items-center justify-center rounded-sm text-muted-foreground opacity-0 transition-opacity duration-150 hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/80 group-hover:opacity-100 data-[state=open]:opacity-100">
					<Scissors aria-hidden className="h-3.5 w-3.5" />
				</button>
			</DropdownMenuTrigger>
			<DropdownMenuContent align="end">
				<DropdownMenuItem disabled={index === 0} className="text-destructive focus:text-destructive" onSelect={() => onCut(index, 'above')}>
					{m.deleteLinesAbove()}
				</DropdownMenuItem>
				<DropdownMenuItem disabled={index >= total - 1} className="text-destructive focus:text-destructive" onSelect={() => onCut(index, 'below')}>
					{m.deleteLinesBelow()}
				</DropdownMenuItem>
			</DropdownMenuContent>
		</DropdownMenu>
	)
}
