import "./Tile.css"

interface Props {
    algebraicNotation: string,
    color: string,
    image?: string
}

export default function Tile({algebraicNotation, color, image}: Props) {

    return (
        <div style={{gridArea: algebraicNotation, backgroundColor: color}} className="Tile">
            {image && <div style={{backgroundImage: `url(${image})`}} className="Tile piece"/>}
        </div>
    )
}