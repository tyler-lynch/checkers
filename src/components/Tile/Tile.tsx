import "./Tile.css"

interface Props {
    algebraicNotation: string,
    color: string,
    image?: string
}

export default function Tile({algebraicNotation, color, image}: Props) {

    return <div style={{gridArea: algebraicNotation, backgroundColor: color}} className="Tile"><img className="Tile img" src={image}/></div>
}