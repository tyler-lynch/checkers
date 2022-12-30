import "./Tile.css"

interface Props {
    algebraicNotation: string,
    color: string
}

export default function Tile({algebraicNotation, color}: Props) {

    return <div style={{gridArea: algebraicNotation, backgroundColor: color}} className="Tile">{algebraicNotation}</div>
}